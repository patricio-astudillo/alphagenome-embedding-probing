#!/usr/bin/env python
"""Task 12 — top-K dimension ablation / redundancy (Figure 5C).

Only chr22's ablation was ever saved. This recomputes it for the requested
chromosomes on the STAGE-MATCHED contrast (A): rank the 3,072 dimensions by
|coefficient| from a probe fit on all discriminative bins, zero the top-K, refit,
and record the AUROC recovery. The surviving Task-3 conclusion is redundancy —
removing the top dimensions and refitting recovers baseline performance because L2
redistributes weight onto correlated dimensions.

Embeddings exist for all 22 autosomes, so --chroms all is feasible (cheap); the
default is the three chromosomes shown in the figure.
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
C, CLASS_WEIGHT, SEED = 1.0, "balanced", 42
K_GRID = [0, 10, 25, 50, 100, 200, 300, 500, 750, 1000]


def assign_blocks(s):
    e = np.linspace(s.min(), s.max() + 1, N_BLOCKS + 1)
    return np.clip(np.searchsorted(e, s, side="right") - 1, 0, N_BLOCKS - 1)


def cv_folds():
    rng = np.random.default_rng(SEED)
    return [(set(range(N_BLOCKS)) - te, te) for te in
            [set(rng.choice(np.arange(N_BLOCKS), CV_TEST_BLOCKS,
                            replace=False).tolist()) for _ in range(CV_N_FOLDS)]]


def cv(X, y, blocks):
    aus = []
    for tr_b, te_b in cv_folds():
        tr = np.isin(blocks, list(tr_b)); te = np.isin(blocks, list(te_b))
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000, class_weight=CLASS_WEIGHT,
                                 random_state=SEED, solver="lbfgs")
        clf.fit(sc.transform(X[tr]), y[tr])
        aus.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
    return aus


def load(chrom, contrast, panel):
    lab = pd.read_parquet(DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
    pos = lab[f"{contrast}_pos_{panel}"].values
    neg = lab[f"{contrast}_neg_{panel}"].values
    m = pos | neg
    sub = lab.loc[m].reset_index(drop=True)
    want = set(sub["bin_id"])
    pf = pq.ParquetFile(DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet")
    rows, ids = [], []
    for b in pf.iter_batches(batch_size=50_000, columns=["bin_id", "embedding"]):
        d = b.to_pydict()
        for bid, e in zip(d["bin_id"], d["embedding"]):
            if bid in want:
                rows.append(np.asarray(e, np.float32)); ids.append(bid)
    X = np.stack(rows)
    order = {b: i for i, b in enumerate(ids)}
    sub = sub[sub["bin_id"].isin(order)].reset_index(drop=True)
    X = X[np.array([order[b] for b in sub["bin_id"]])]
    y = sub[f"{contrast}_pos_{panel}"].values.astype(int)
    fin = np.isfinite(X).all(1)
    return X[fin], y[fin], assign_blocks(sub["start"].values[fin])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--contrast", default="A")
    ap.add_argument("--panel", default="five")
    ap.add_argument("--out", default="revision/results/task12")
    a = ap.parse_args()
    if a.chroms == ["all"]:
        a.chroms = [f"chr{i}" for i in range(1, 23)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {}

    for chrom in a.chroms:
        print(f"\n{chrom} (contrast {a.contrast})", flush=True)
        X, y, blocks = load(chrom, a.contrast, a.panel)
        # rank dims by |coef| from a full-data fit
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=C, max_iter=2000, class_weight=CLASS_WEIGHT,
                                 random_state=SEED, solver="lbfgs").fit(sc.transform(X), y)
        ranking = np.argsort(-np.abs(clf.coef_.ravel()))
        base = None; curve = {}
        for k in K_GRID:
            Xk = X.copy()
            if k > 0:
                Xk[:, ranking[:k]] = 0.0
            aus = cv(Xk, y, blocks)
            mu, sdv = float(np.mean(aus)), float(np.std(aus))
            if k == 0:
                base = mu
            curve[str(k)] = {"mean": mu, "std": sdv, "delta": mu - base}
            print(f"    K={k:5d}  AUROC={mu:.4f}  Δ={mu-base:+.4f}")
        rep[chrom] = {"contrast": a.contrast, "baseline_auroc": base, "curve": curve}
        del X
        (out / f"task12_ablation_{a.contrast}.json").write_text(json.dumps(rep, indent=2))

    print(f"\nRecovery at K=1000 (Δ from baseline):")
    for c in rep:
        print(f"  {c}: {rep[c]['curve']['1000']['delta']:+.4f}")
    print(f"\nwrote {out}/task12_ablation_{a.contrast}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
