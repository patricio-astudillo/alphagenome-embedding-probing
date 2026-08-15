#!/usr/bin/env python
"""Task 2 — the Jaccard null, done properly.

WHAT THE PAPER DOES
  phase_b_q3_feature_importance.py:81 `expected_jaccard_random` computes
      E[|A n B|] = K^2/N ;  E[|A u B|] = 2K - K^2/N
      -> J = (K^2/N) / (2K - K^2/N) = K/(2N-K)
  which IS the correct Jaccard null. But
  figure_5_distributed_encoding.py:189 PLOTS `k / N_TOTAL_DIMS`, labelled
  "Random (K/N)". So the stored numbers use the right null and the published
  FIGURE draws the wrong one.

  This matters in the dangerous direction: K/(2N-K) < K/N for all 0<K<N, so the
  drawn baseline sits ABOVE the true null. Overlaps described as "tracking the
  random baseline closely" may in fact sit ABOVE random.

WHAT THIS SCRIPT DOES
  1. Refits the probe per chromosome on ALL discriminative bins (as phase_b_q3
     does -- no CV; the point is stable coefficients), real and shuffled labels.
  2. Computes top-K dimension overlap for every chromosome pair over the full K
     range, under BOTH metrics:
        Jaccard            J = |AnB| / |AuB|   (= c/(2K-c) for equal-size sets)
        overlap coefficient O = |AnB| / K
     against BOTH analytic nulls:
        Jaccard null            K/(2N-K)
        overlap-coefficient null K/N
  3. Derives the null EMPIRICALLY by permuting dimension identities (many draws),
     because the analytic form plugs E[c] into a ratio and E[f(c)] != f(E[c]);
     the approximation may not hold at large K relative to N=3072.

  Both metrics are reported. No metric is selected on the basis of which is
  kinder to the manuscript.

Embeddings exist for all 22 autosomes, so this runs on 231 chromosome pairs
rather than the published 3.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
N_DIMS = 3072
C = 1.0
CLASS_WEIGHT = "balanced"
RANDOM_STATE = 42

K_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000]


def load_keep_embeddings(chrom: str):
    """Discriminative bins only (cardiac_consistent | noncardiac_only), with
    non-finite rows dropped (chr4/chr7 carry a handful -- see task1 note)."""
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

    finite = np.isfinite(X).all(axis=1)
    if not finite.all():
        print(f"    dropped {int((~finite).sum())} non-finite bins")
        X, y = X[finite], y[finite]
    return X, y


def coef_ranking(X, y, seed, shuffle=False):
    """|coef| ranking of the 3072 dims from a probe fit on ALL bins."""
    yy = y.copy()
    if shuffle:
        yy = np.random.default_rng(seed).permutation(yy)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight=CLASS_WEIGHT,
                             random_state=seed, solver="lbfgs")
    clf.fit(sc.transform(X), yy)
    coef = clf.coef_.ravel()
    return np.argsort(-np.abs(coef)).astype(np.int32)


def jaccard_from_count(c, k):
    return c / (2 * k - c) if (2 * k - c) > 0 else 0.0


def empirical_null(k, n=N_DIMS, n_draws=2000, seed=0):
    """Permute dimension identities: two independent uniform K-subsets of N.
    Returns the sampled distribution of BOTH metrics."""
    rng = np.random.default_rng(seed)
    js, os_ = np.empty(n_draws), np.empty(n_draws)
    for i in range(n_draws):
        a = rng.choice(n, k, replace=False)
        b = rng.choice(n, k, replace=False)
        c = np.intersect1d(a, b, assume_unique=True).size
        js[i] = jaccard_from_count(c, k)
        os_[i] = c / k
    return js, os_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+",
                    default=[f"chr{i}" for i in range(1, 23)])
    ap.add_argument("--published-only", action="store_true",
                    help="restrict pair table to chr22/chr11/chr1 (the published 3)")
    ap.add_argument("--n-draws", type=int, default=2000)
    ap.add_argument("--out", default="revision/results/task2")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cache = out / "coef_rankings.npz"
    if cache.exists():
        z = np.load(cache)
        rank = {k: z[k] for k in z.files}
        print(f"loaded cached coefficient rankings: {sorted(rank)}")
    else:
        rank = {}
        for ch in a.chroms:
            print(f"\n{ch}: fitting probe on all discriminative bins...")
            X, y = load_keep_embeddings(ch)
            print(f"    X={X.shape}  pos={int(y.sum())}  neg={int((y == 0).sum())}")
            rank[f"{ch}__real"] = coef_ranking(X, y, RANDOM_STATE, shuffle=False)
            rank[f"{ch}__shuf"] = coef_ranking(X, y, RANDOM_STATE, shuffle=True)
            del X
        np.savez_compressed(cache, **rank)
        print(f"\ncached -> {cache}")

    chroms = [c for c in a.chroms if f"{c}__real" in rank]
    pairs = list(combinations(chroms, 2))
    if a.published_only:
        pub = ["chr22", "chr11", "chr1"]
        pairs = [p for p in combinations(pub, 2)]
    print(f"\n{len(chroms)} chromosomes, {len(pairs)} pairs")

    # ---- empirical null per K ------------------------------------------
    print("\ndrawing empirical null (permuted dimension identities)...")
    null = {}
    for k in K_GRID:
        js, os_ = empirical_null(k, N_DIMS, a.n_draws, seed=k)
        null[k] = {
            "jaccard_mean": float(js.mean()),
            "jaccard_p95": float(np.percentile(js, 95)),
            "jaccard_sd": float(js.std()),
            "overlap_mean": float(os_.mean()),
            "overlap_p95": float(np.percentile(os_, 95)),
            "overlap_sd": float(os_.std()),
            "analytic_jaccard_null": k / (2 * N_DIMS - k),
            "analytic_overlap_null": k / N_DIMS,
            "figure5_plotted_null_K_over_N": k / N_DIMS,
        }

    # ---- observed overlaps ---------------------------------------------
    rows = []
    for k in K_GRID:
        for x, yv in pairs:
            A = set(rank[f"{x}__real"][:k].tolist())
            B = set(rank[f"{yv}__real"][:k].tolist())
            c = len(A & B)
            rows.append({"K": k, "pair": f"{x}|{yv}", "kind": "real_vs_real",
                         "count": c, "jaccard": jaccard_from_count(c, k),
                         "overlap_coef": c / k})
        for ch in chroms:
            A = set(rank[f"{ch}__real"][:k].tolist())
            B = set(rank[f"{ch}__shuf"][:k].tolist())
            c = len(A & B)
            rows.append({"K": k, "pair": ch, "kind": "real_vs_shuffled",
                         "count": c, "jaccard": jaccard_from_count(c, k),
                         "overlap_coef": c / k})
    df = pd.DataFrame(rows)
    df.to_csv(out / "task2_overlaps.csv", index=False)

    # ---- report ---------------------------------------------------------
    print(f"\n{'='*100}")
    print("CROSS-CHROMOSOME top-K overlap (real vs real), both metrics, "
          "vs correct + empirical nulls")
    print(f"{'='*100}")
    print(f"{'K':>5s} | {'JACCARD':>28s} | {'null K/(2N-K)':>13s} {'emp':>7s} "
          f"{'emp p95':>8s} {'x null':>7s} {'>p95':>6s} | "
          f"{'OVERLAP COEF':>16s} | {'null K/N':>9s} {'x null':>7s}")
    print(f"{'':5s} | {'mean [min, max]':>28s} |")
    summary = {}
    for k in K_GRID:
        d = df[(df.K == k) & (df.kind == "real_vs_real")]
        j, o = d["jaccard"].values, d["overlap_coef"].values
        nl = null[k]
        frac_above = float((j > nl["jaccard_p95"]).mean())
        summary[k] = {
            "n_pairs": len(d),
            "jaccard_mean": float(j.mean()), "jaccard_min": float(j.min()),
            "jaccard_max": float(j.max()),
            "overlap_mean": float(o.mean()),
            "frac_pairs_above_empirical_p95": frac_above,
            "jaccard_fold_over_correct_null": float(j.mean() / nl["jaccard_mean"]),
            "overlap_fold_over_KN_null": float(o.mean() / nl["overlap_mean"]),
            **nl,
        }
        print(f"{k:5d} | {j.mean():8.4f} [{j.min():.4f}, {j.max():.4f}]"
              f"{'':6s} | {nl['analytic_jaccard_null']:13.4f} "
              f"{nl['jaccard_mean']:7.4f} {nl['jaccard_p95']:8.4f} "
              f"{j.mean() / nl['jaccard_mean']:7.2f} {100 * frac_above:5.0f}% | "
              f"{o.mean():16.4f} | {nl['analytic_overlap_null']:9.4f} "
              f"{o.mean() / nl['overlap_mean']:7.2f}")

    print(f"\n{'='*100}")
    print("REAL vs SHUFFLED (same chromosome) — the paper's existing control")
    print(f"{'='*100}")
    print(f"{'K':>5s} | {'jaccard mean':>12s} | {'emp null':>9s} {'x null':>7s}")
    shuf = {}
    for k in K_GRID:
        d = df[(df.K == k) & (df.kind == "real_vs_shuffled")]
        j = d["jaccard"].values
        nl = null[k]
        shuf[k] = {"jaccard_mean": float(j.mean()),
                   "fold_over_null": float(j.mean() / nl["jaccard_mean"])}
        print(f"{k:5d} | {j.mean():12.4f} | {nl['jaccard_mean']:9.4f} "
              f"{j.mean() / nl['jaccard_mean']:7.2f}")

    print(f"\n{'='*100}")
    print("ANALYTIC vs EMPIRICAL NULL — does the closed form hold?")
    print(f"{'='*100}")
    print(f"{'K':>5s} {'analytic K/(2N-K)':>18s} {'empirical mean':>15s} "
          f"{'rel. error':>11s}")
    for k in K_GRID:
        nl = null[k]
        an, em = nl["analytic_jaccard_null"], nl["jaccard_mean"]
        print(f"{k:5d} {an:18.5f} {em:15.5f} {100 * (an - em) / em:10.2f}%")

    (out / "task2_summary.json").write_text(json.dumps(
        {"n_chroms": len(chroms), "n_pairs": len(pairs),
         "cross_chrom": summary, "real_vs_shuffled": shuf}, indent=2))
    print(f"\nwrote {out/'task2_summary.json'} and {out/'task2_overlaps.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
