#!/usr/bin/env python
"""Task 5a — is chr22 under-supervised, or compositionally peculiar?

The manuscript's "supervision-bound" narrative is load-bearing in three places and
rests on ONE claim: chr22 underperforms because it has fewer labelled bins. Tested
here directly.

The paper fit a monotone trend on THREE points (chr22 n=25,565, chr11 n=64,227,
chr1 n=108,863). But chr22 is not even the smallest autosome (chr21/18/19/20 have
fewer bins), and at natural n, chr21 (18,164 bins) OUTSCORES chr22 (25,565) --
already a hint that n is not the whole story.

THE TEST. Subsample every autosome to a COMMON n and refit the probe (R repeats,
coordinate-blocked CV preserved). If performance is purely supervision-bound, all
chromosomes converge at matched n. If chr22 (and chr19) stay low at matched n, they
have a compositional/technical peculiarity and the supervision-bound interpretation
is wrong in all three places.

Also: the continuous n-sweep on chr1 (small n -> full), the actual shape of the
supervision curve rather than three points.

Contrast B (the published cardiac_consistent vs noncardiac_only) is the primary,
since that is what the manuscript's claim is about. Contrast A (stage-matched) is
run too, so the conclusion is checked on the clean design as well.

Embeddings only -- runs on all 22 autosomes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
N_BLOCKS, CV_TEST_BLOCKS, CV_N_FOLDS = 10, 2, 5
C, CLASS_WEIGHT, BASE_SEED = 1.0, "balanced", 42


def assign_blocks(starts):
    edges = np.linspace(starts.min(), starts.max() + 1, N_BLOCKS + 1)
    return np.clip(np.searchsorted(edges, starts, side="right") - 1,
                   0, N_BLOCKS - 1).astype(np.int32)


def cv_folds(seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(CV_N_FOLDS):
        te = set(rng.choice(np.arange(N_BLOCKS), CV_TEST_BLOCKS,
                            replace=False).tolist())
        out.append((set(range(N_BLOCKS)) - te, te))
    return out


def probe_auroc(X, y, starts, seed):
    """One coordinate-blocked CV pass; returns mean fold AUROC."""
    blocks = assign_blocks(starts)
    aus = []
    for tr_b, te_b in cv_folds(seed):
        tr = np.isin(blocks, list(tr_b))
        te = np.isin(blocks, list(te_b))
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000, class_weight=CLASS_WEIGHT,
                                 random_state=BASE_SEED, solver="lbfgs")
        clf.fit(sc.transform(X[tr]), y[tr])
        s = clf.predict_proba(sc.transform(X[te]))[:, 1]
        aus.append(roc_auc_score(y[te], s))
    return float(np.mean(aus)) if aus else float("nan")


def subsample(y, n_target, seed):
    """Indices of a size-n_target subsample preserving the positive fraction."""
    rng = np.random.default_rng(seed)
    if n_target >= len(y):
        return np.arange(len(y))
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    n_pos = int(round(n_target * len(pos) / len(y)))
    n_pos = max(20, min(len(pos), n_pos))
    n_neg = max(20, min(len(neg), n_target - n_pos))
    return np.concatenate([rng.choice(pos, n_pos, False),
                           rng.choice(neg, n_neg, False)])


def load(chrom, contrast, panel):
    lab = pd.read_parquet(
        DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
    pos = lab[f"{contrast}_pos_{panel}"].values
    neg = lab[f"{contrast}_neg_{panel}"].values
    m = pos | neg
    sub = lab.loc[m].reset_index(drop=True)
    wanted = set(sub["bin_id"])
    pf = pq.ParquetFile(
        DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet")
    rows, ids = [], []
    for b in pf.iter_batches(batch_size=50_000, columns=["bin_id", "embedding"]):
        d = b.to_pydict()
        for bid, e in zip(d["bin_id"], d["embedding"]):
            if bid in wanted:
                rows.append(np.asarray(e, dtype=np.float32)); ids.append(bid)
    X = np.stack(rows)
    order = {b: i for i, b in enumerate(ids)}
    sub = sub[sub["bin_id"].isin(order)].reset_index(drop=True)
    X = X[np.array([order[b] for b in sub["bin_id"]])]
    y = sub[f"{contrast}_pos_{panel}"].values.astype(int)
    starts = sub["start"].values
    fin = np.isfinite(X).all(1)
    return X[fin], y[fin], starts[fin]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+",
                    default=[f"chr{i}" for i in range(1, 23)])
    ap.add_argument("--contrast", default="B", choices=["A", "B"])
    ap.add_argument("--panel", default="five")
    ap.add_argument("--n-target", type=int, default=15000,
                    help="common bin count to subsample all chroms to")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--sweep-chrom", default="chr1")
    ap.add_argument("--out", default="revision/results/task5")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {"contrast": a.contrast, "n_target": a.n_target,
           "repeats": a.repeats, "matched_n": {}, "full_n": {}, "sweep": {}}

    print(f"{'='*76}\nMATCHED-n PROBE  (contrast {a.contrast}, "
          f"n_target={a.n_target}, {a.repeats} repeats)\n{'='*76}")
    print(f"  {'chrom':>6s} {'full n':>7s} {'full AUROC':>10s} "
          f"{'matched AUROC':>14s} {'sd':>6s}")
    for chrom in a.chroms:
        X, y, starts = load(chrom, a.contrast, a.panel)
        full = probe_auroc(X, y, starts, BASE_SEED)
        aus = []
        for r in range(a.repeats):
            idx = subsample(y, a.n_target, seed=1000 * r + 7)
            aus.append(probe_auroc(X[idx], y[idx], starts[idx], BASE_SEED))
        aus = np.array(aus)
        rep["full_n"][chrom] = {"n": int(len(y)), "auroc": full}
        rep["matched_n"][chrom] = {"auroc_mean": float(aus.mean()),
                                   "auroc_sd": float(aus.std())}
        print(f"  {chrom:>6s} {len(y):7d} {full:10.4f} {aus.mean():14.4f} "
              f"{aus.std():6.4f}", flush=True)
        (out / f"task5a_matched_n_{a.contrast}.json").write_text(
            json.dumps(rep, indent=2))
        del X

    # continuous sweep on one chromosome
    print(f"\n{'='*76}\nCONTINUOUS n-SWEEP on {a.sweep_chrom} "
          f"(contrast {a.contrast})\n{'='*76}")
    X, y, starts = load(a.sweep_chrom, a.contrast, a.panel)
    grid = [2000, 4000, 6000, 9000, 13000, 18000, 25000, 35000, 50000,
            75000, len(y)]
    grid = sorted(set(n for n in grid if n <= len(y)))
    print(f"  {'n':>7s} {'AUROC':>8s} {'sd':>6s}")
    for n in grid:
        aus = []
        for r in range(a.repeats):
            idx = subsample(y, n, seed=2000 * r + 3)
            aus.append(probe_auroc(X[idx], y[idx], starts[idx], BASE_SEED))
        aus = np.array(aus)
        rep["sweep"][str(n)] = {"auroc_mean": float(aus.mean()),
                                "auroc_sd": float(aus.std())}
        print(f"  {n:7d} {aus.mean():8.4f} {aus.std():6.4f}", flush=True)
        (out / f"task5a_matched_n_{a.contrast}.json").write_text(
            json.dumps(rep, indent=2))

    # verdict
    print(f"\n{'='*76}\nVERDICT\n{'='*76}")
    mn = rep["matched_n"]
    vals = {c: mn[c]["auroc_mean"] for c in mn}
    order = sorted(vals, key=vals.get)
    print(f"  At matched n={a.n_target}, lowest-scoring chromosomes:")
    for c in order[:5]:
        print(f"    {c:>6s}: {vals[c]:.4f}  (full-n {rep['full_n'][c]['auroc']:.4f}, "
              f"full n={rep['full_n'][c]['n']})")
    print(f"  highest:")
    for c in order[-3:]:
        print(f"    {c:>6s}: {vals[c]:.4f}")
    spread = max(vals.values()) - min(vals.values())
    print(f"\n  spread at matched n = {spread:.4f}")
    print(f"  chr22 rank at matched n: "
          f"{order.index('chr22')+1}/{len(order)} (1=lowest)")
    print("\n  If chr22 stays near the bottom at matched n, its weakness is")
    print("  COMPOSITIONAL, not supervision-bound -> the three interpretations")
    print("  that rest on 'chr22 has fewer bins' are wrong.")
    print("  If all chromosomes converge at matched n, supervision-bound holds.")
    print(f"\nwrote {out}/task5a_matched_n_{a.contrast}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
