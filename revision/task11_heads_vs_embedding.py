#!/usr/bin/env python
"""Task 11 — embedding probe vs AlphaGenome output-head classifiers, recomputed on
the STAGE-MATCHED contrast (Figure 6A).

The original phase-D heads comparison was run on the confounded labels
(cardiac_consistent = contrast B), and its headline — the +0.107 embedding-vs-panel
"gap" — is the supervision-bound gap RETRACTED in the revision (Task 5). Wiring the
old numbers into Figure 6A would reintroduce retracted framing. So we recompute the
comparison on BOTH contrasts (A stage-matched, B published) for the three
chromosomes that have DNase predict tensors. No new AlphaGenome inference: the head
predictions are the same, only the labels change.

Four classifiers on identical bins / coordinate-blocked CV:
  embedding   3072-d shared embedding (the probe)
  heads_9     mean of the 9 tracks matching our 9 ENCODE biosamples
  heads_95    the 95 primary-tissue DNase tracks
  heads_305   all 305 informative DNase tracks (the "full" output; not 384)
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
META = DATA_ROOT / "track_metadata" / "track_metadata_dnase.json"
N_BLOCKS, CV_TEST_BLOCKS, CV_N_FOLDS = 10, 2, 5
C, CLASS_WEIGHT, SEED = 1.0, "balanced", 42
IDX9 = [257, 256, 285, 255, 260, 221, 262, 245, 253]   # the 9 matched biosamples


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
    return (float(np.mean(aus)), float(np.std(aus))) if aus else (float("nan"),) * 2


def load_emb(chrom, ids):
    pf = pq.ParquetFile(DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet")
    rows, order = [], {}
    want = set(ids)
    for b in pf.iter_batches(batch_size=50_000, columns=["bin_id", "embedding"]):
        d = b.to_pydict()
        for bid, e in zip(d["bin_id"], d["embedding"]):
            if bid in want:
                order[bid] = len(rows); rows.append(np.asarray(e, np.float32))
    return np.stack(rows), order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--panel", default="five")
    ap.add_argument("--out", default="revision/results/task11")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META.read_text())
    tissue_idx = [int(e["track_index"]) for e in meta if e["biosample_type"] == "tissue"]
    rep = {}

    for chrom in a.chroms:
        pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
        if not pp.exists():
            print(f"{chrom}: no predict tensor, skip"); continue
        print(f"\n{'='*70}\n{chrom}\n{'='*70}", flush=True)
        lab = pd.read_parquet(DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
        tab = pq.read_table(pp, columns=["bin_id", "dnase_tracks"])
        bids = tab.column("bin_id").to_pylist()
        T = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
            zero_copy_only=False).astype(np.float32).reshape(len(bids), -1)[:, :305]
        tmap = {b: i for i, b in enumerate(bids)}
        rep[chrom] = {}

        for contrast in ["A", "B"]:
            pos = lab[f"{contrast}_pos_{a.panel}"].values
            neg = lab[f"{contrast}_neg_{a.panel}"].values
            m = pos | neg
            sub = lab.loc[m].reset_index(drop=True)
            sub = sub[sub["bin_id"].isin(tmap)].reset_index(drop=True)
            rows = np.array([tmap[b] for b in sub["bin_id"]])
            y = sub[f"{contrast}_pos_{a.panel}"].values.astype(int)
            blocks = assign_blocks(sub["start"].values)
            Tt = T[rows]

            Emb, order = load_emb(chrom, sub["bin_id"].tolist())
            keep = sub["bin_id"].isin(order).values
            Emb = Emb[np.array([order[b] for b in sub.loc[keep, "bin_id"]])]
            yk, bk = y[keep], blocks[keep]
            Ttk = Tt[keep]

            res = {}
            res["embedding"] = cv(Emb, yk, bk)
            res["heads_9"] = cv(Ttk[:, IDX9].mean(axis=1, keepdims=True), yk, bk)
            res["heads_95"] = cv(Ttk[:, tissue_idx], yk, bk)
            res["heads_305"] = cv(Ttk, yk, bk)
            rep[chrom][contrast] = {k: {"auroc": v[0], "sd": v[1]} for k, v in res.items()}
            rep[chrom][contrast]["gap_305_minus_emb"] = res["heads_305"][0] - res["embedding"][0]
            rep[chrom][contrast]["gap_95_minus_emb"] = res["heads_95"][0] - res["embedding"][0]
            rep[chrom][contrast]["n"] = int(len(yk))
            print(f"  contrast {contrast} (n={len(yk)}): "
                  f"emb={res['embedding'][0]:.3f} 9trk={res['heads_9'][0]:.3f} "
                  f"95trk={res['heads_95'][0]:.3f} 305trk={res['heads_305'][0]:.3f} "
                  f"| gap(305-emb)={res['heads_305'][0]-res['embedding'][0]:+.3f}")
            del Emb
        del T
        (out / "task11_heads_vs_embedding.json").write_text(json.dumps(rep, indent=2))

    print(f"\n{'='*70}\nGAP (305-track − embedding) by contrast — is it still monotone?\n{'='*70}")
    for contrast in ["A", "B"]:
        gaps = {c: rep[c][contrast]["gap_305_minus_emb"] for c in rep if contrast in rep[c]}
        print(f"  contrast {contrast}: " + "  ".join(f"{c}={g:+.3f}" for c, g in gaps.items()))
    print("\n  On contrast B the original monotone gap (+0.10→+0.04→−0.01) is the")
    print("  retracted supervision-bound artifact; report contrast A and describe")
    print("  the comparison without the supervision-bound interpretation.")
    print(f"\nwrote {out}/task11_heads_vs_embedding.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
