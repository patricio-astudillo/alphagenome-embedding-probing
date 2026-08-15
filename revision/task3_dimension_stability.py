#!/usr/bin/env python
"""Task 3 — dimension stability under reseeding. The missing control.

THE QUESTION (Reviewer 1, major comment 5). The paper argues tissue identity is
distributed and redundant because (a) top-K dim sets barely overlap across
chromosomes and (b) real-label top-50 barely overlaps shuffled-label top-50. But
(b) only establishes that the selected dims DEPEND ON THE LABELS. It does not
establish that any individual dimension is robustly associated with cardiac state.
The same pattern is produced by L2 coefficient rankings being unstable among
correlated features -- a much less interesting story.

WHAT TASK 2 ALREADY SHOWED. Against the CORRECT null K/(2N-K):
    cross-chrom real-vs-real  @K=50: 0.0333  (3.9x null)
    same-chrom real-vs-SHUF   @K=50: 0.0313  (3.7x null)
They are the same. A shuffled-label probe picks dims overlapping the real-label
probe as much as a real-label probe on another chromosome does. So the overlap
that exists is largely LABEL-INDEPENDENT, and argument (b) is void.

THE DECIDING CONTROL. Same chromosome, same REAL labels, only the data subsample
varies. Note lbfgs is deterministic: varying `random_state` alone reproduces the
coefficients bit-for-bit. The variation must come from the data, which is what the
reviewer actually asked for ("different initializations / subsampled data sets /
regions"). We use two independent perturbation modes:

    subsample : refit on a random `--frac` of the discriminative bins
    blocks    : refit holding out 2 of the 10 coordinate blocks (region-level,
                matching the published CV geometry)

Then one plot, three curves, one null:
    (i)   same-chromosome  real vs real   <- THE MISSING CONTROL
    (ii)  cross-chromosome real vs real
    (iii) same-chromosome  real vs shuffled
    null: empirical, by permuting dimension identities

READING IT
    (i) >> (ii),(iii)  -> a stable per-chromosome cardiac signature exists.
                          The encoding is chromosome-specific, not "distributed".
    (i) ~= (iii)       -> chromosome and labels BOTH make no difference. The
                          rankings are unstable among correlated features and the
                          "distributed coding" section is not supportable as
                          written; it must be reframed as coefficient instability.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
N_DIMS = 3072
C = 1.0
CLASS_WEIGHT = "balanced"
N_BLOCKS = 10
CV_TEST_BLOCKS = 2

K_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000]


def load_keep(chrom):
    lab = pd.read_parquet(
        DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet")
    keep = (lab["cardiac_consistent"] | lab["noncardiac_only"]).values
    wanted = set(lab.loc[keep, "bin_id"])
    pf = pq.ParquetFile(
        DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet")
    rows, ids = [], []
    for b in pf.iter_batches(batch_size=50_000, columns=["bin_id", "embedding"]):
        d = b.to_pydict()
        for bid, e in zip(d["bin_id"], d["embedding"]):
            if bid in wanted:
                rows.append(np.asarray(e, dtype=np.float32))
                ids.append(bid)
    X = np.stack(rows)
    row = lab.loc[keep].set_index("bin_id").loc[ids].reset_index()
    y = row["cardiac_consistent"].values.astype(int)
    starts = row["start"].values
    fin = np.isfinite(X).all(axis=1)
    if not fin.all():
        print(f"    dropped {int((~fin).sum())} non-finite bins")
    return X[fin], y[fin], starts[fin]


def assign_blocks(starts, n_blocks=N_BLOCKS):
    edges = np.linspace(starts.min(), starts.max() + 1, n_blocks + 1)
    return np.clip(np.searchsorted(edges, starts, side="right") - 1,
                   0, n_blocks - 1).astype(np.int32)


def fit_ranking(X, y, seed, mode, frac, blocks=None, shuffle=False):
    """Refit the probe under one data perturbation; return |coef| ranking."""
    rng = np.random.default_rng(seed)
    if mode == "subsample":
        idx = rng.choice(len(y), size=int(frac * len(y)), replace=False)
    elif mode == "blocks":
        test = rng.choice(N_BLOCKS, size=CV_TEST_BLOCKS, replace=False)
        idx = np.flatnonzero(~np.isin(blocks, test))
    else:
        raise ValueError(mode)

    Xs, ys = X[idx], y[idx]
    if shuffle:
        ys = rng.permutation(ys)
    sc = StandardScaler().fit(Xs)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight=CLASS_WEIGHT,
                             random_state=seed, solver="lbfgs")
    clf.fit(sc.transform(Xs), ys)
    return np.argsort(-np.abs(clf.coef_.ravel())).astype(np.int32)


def jac(a, b, k):
    c = len(set(a[:k].tolist()) & set(b[:k].tolist()))
    return c / (2 * k - c) if (2 * k - c) > 0 else 0.0


def empirical_null(k, n=N_DIMS, draws=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.empty(draws)
    for i in range(draws):
        a = rng.choice(n, k, replace=False)
        b = rng.choice(n, k, replace=False)
        c = np.intersect1d(a, b, assume_unique=True).size
        v[i] = c / (2 * k - c) if (2 * k - c) > 0 else 0.0
    return float(v.mean()), float(np.percentile(v, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--n-probes", type=int, default=20)
    ap.add_argument("--mode", default="subsample", choices=["subsample", "blocks"])
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--out", default="revision/results/task3")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cache = out / f"rankings_{a.mode}_{a.n_probes}.npz"
    if cache.exists():
        z = np.load(cache)
        R = {k: z[k] for k in z.files}
        print(f"loaded cached rankings ({len(R)} arrays)")
    else:
        R = {}
        for ch in a.chroms:
            print(f"\n{ch}: loading...")
            X, y, starts = load_keep(ch)
            blocks = assign_blocks(starts)
            print(f"    X={X.shape}  pos={int(y.sum())}  neg={int((y==0).sum())}")
            print(f"    fitting {a.n_probes} real + {a.n_probes} shuffled probes "
                  f"(mode={a.mode}, frac={a.frac}, n_jobs={a.n_jobs})...")
            for tag, shuf in [("real", False), ("shuf", True)]:
                res = Parallel(n_jobs=a.n_jobs, verbose=1)(
                    delayed(fit_ranking)(X, y, 1000 * s + 7, a.mode, a.frac,
                                         blocks, shuf)
                    for s in range(a.n_probes))
                for s, r in enumerate(res):
                    R[f"{ch}__{tag}__{s}"] = r
            del X
        np.savez_compressed(cache, **R)
        print(f"\ncached -> {cache}")

    chroms = a.chroms
    P = a.n_probes

    print("\ndrawing empirical null...")
    null = {k: empirical_null(k, seed=k) for k in K_GRID}

    # --- the four curves --------------------------------------------------
    # (iv) is the clean test of LABEL-DRIVEN cross-chromosome reuse: it breaks the
    # labels AND crosses chromosomes, so it carries the same label-independent
    # selection bias as (ii) but none of the cardiac signal. If (ii) ~= (iv) there
    # is no label-driven reuse across chromosomes at all.
    rows = []
    for k in K_GRID:
        same_rr, cross_rr, same_rs, cross_rs = [], [], [], []

        for ch in chroms:                      # (i) THE MISSING CONTROL
            for i, j in combinations(range(P), 2):
                same_rr.append(jac(R[f"{ch}__real__{i}"], R[f"{ch}__real__{j}"], k))

        for x, yv in combinations(chroms, 2):  # (ii) cross-chromosome
            for i in range(P):
                for j in range(P):
                    cross_rr.append(jac(R[f"{x}__real__{i}"],
                                        R[f"{yv}__real__{j}"], k))

        for ch in chroms:                      # (iii) real vs shuffled, same chrom
            for i in range(P):
                for j in range(P):
                    same_rs.append(jac(R[f"{ch}__real__{i}"],
                                       R[f"{ch}__shuf__{j}"], k))

        for x, yv in combinations(chroms, 2):  # (iv) cross-chrom, labels broken
            for i in range(P):
                for j in range(P):
                    cross_rs.append(jac(R[f"{x}__real__{i}"],
                                        R[f"{yv}__shuf__{j}"], k))
                    cross_rs.append(jac(R[f"{yv}__real__{i}"],
                                        R[f"{x}__shuf__{j}"], k))

        nm, np95 = null[k]
        e = {"K": k, "null_mean": nm, "null_p95": np95,
             "same_chrom_real_real": float(np.mean(same_rr)),
             "same_chrom_real_real_sd": float(np.std(same_rr)),
             "cross_chrom_real_real": float(np.mean(cross_rr)),
             "cross_chrom_real_real_sd": float(np.std(cross_rr)),
             "same_chrom_real_shuf": float(np.mean(same_rs)),
             "same_chrom_real_shuf_sd": float(np.std(same_rs)),
             "cross_chrom_real_shuf": float(np.mean(cross_rs)),
             "cross_chrom_real_shuf_sd": float(np.std(cross_rs))}
        rows.append(e)

    df = pd.DataFrame(rows)
    df.to_csv(out / f"task3_curves_{a.mode}.csv", index=False)

    print(f"\n{'='*104}")
    print(f"TOP-K DIMENSION OVERLAP (Jaccard), mode={a.mode}, "
          f"{P} probes/chrom, chroms={','.join(chroms)}")
    print(f"{'='*104}")
    print(f"{'K':>5s} | {'(i) SAME real-real':>18s} {'(ii) CROSS real-real':>20s} "
          f"{'(iii) SAME real-shuf':>20s} {'(iv) CROSS real-shuf':>20s} | "
          f"{'null':>7s} | {'(i)/(iii)':>9s} {'(ii)/(iv)':>9s}")
    for e in rows:
        r_shuf = (e["same_chrom_real_real"] / e["same_chrom_real_shuf"]
                  if e["same_chrom_real_shuf"] > 0 else float("nan"))
        r_cross = (e["cross_chrom_real_real"] / e["cross_chrom_real_shuf"]
                   if e["cross_chrom_real_shuf"] > 0 else float("nan"))
        print(f"{e['K']:5d} | {e['same_chrom_real_real']:10.4f}"
              f"+/-{e['same_chrom_real_real_sd']:.3f}  "
              f"{e['cross_chrom_real_real']:12.4f}"
              f"+/-{e['cross_chrom_real_real_sd']:.3f}  "
              f"{e['same_chrom_real_shuf']:12.4f}"
              f"+/-{e['same_chrom_real_shuf_sd']:.3f}  "
              f"{e['cross_chrom_real_shuf']:12.4f}"
              f"+/-{e['cross_chrom_real_shuf_sd']:.3f} | "
              f"{e['null_mean']:7.4f} | {r_shuf:9.2f} {r_cross:9.2f}")

    print(f"\n{'='*104}")
    print("VERDICT")
    print(f"{'='*104}")
    for lbl in ["K=50", "K=500"]:
        k = int(lbl.split("=")[1])
        e = next(x for x in rows if x["K"] == k)
        print(f"\n  {lbl}")
        print(f"    WITHIN-chromosome stability   (i)/(iii) = "
              f"{e['same_chrom_real_real'] / e['same_chrom_real_shuf']:.2f}x   "
              f"[{e['same_chrom_real_real']:.4f} vs {e['same_chrom_real_shuf']:.4f}]")
        print(f"    label-driven CROSS-chrom reuse (ii)/(iv) = "
              f"{e['cross_chrom_real_real'] / e['cross_chrom_real_shuf']:.2f}x   "
              f"[{e['cross_chrom_real_real']:.4f} vs "
              f"{e['cross_chrom_real_shuf']:.4f}]")
    print("\n  (i)/(iii) >> 1 -> dimension selection IS stable and label-driven")
    print("                    within a chromosome. Refutes 'coefficient")
    print("                    instability among correlated features'.")
    print("  (ii)/(iv) ~= 1 -> once the label-independent selection bias is")
    print("                    accounted for, there is NO label-driven dimension")
    print("                    reuse across chromosomes. The signature is")
    print("                    chromosome-specific.")

    (out / f"task3_summary_{a.mode}.json").write_text(json.dumps(
        {"mode": a.mode, "n_probes": P, "chroms": chroms,
         "frac": a.frac, "curves": rows}, indent=2))
    print(f"\nwrote {out}/task3_summary_{a.mode}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
