#!/usr/bin/env python
"""Task 1c — what IS column 262?

Established so far:
  * local DNase output = 384 cols, of which 305..383 are identically zero, so
    human catalog tracks 0..304 map 1:1 onto columns 0..304.
  * col 262 (catalog: "kidney | tissue | adult", the unique UBERON:0002113
    entry) ranks 288th of 305 at predicting ENCODE kidney peaks, and scores
    0.661 (>0.5) for cardiac bins vs real kidney-peak bins -- i.e. it prefers
    heart chromatin to kidney chromatin. Every other head self-identifies at
    rank 1-7.

Two tests to characterise it:
  1. Specificity scan. For every column, AUROC on the strict tissue_vs_other
     task (tissue-only bins vs other-tissue-only bins) for each of the 9
     biosamples. The true head for a tissue should top its own scan. Where does
     262 top out -- which tissue does it actually encode?
  2. Correlation structure. Which columns is 262 most correlated with across
     all bins, and what are those tracks in the catalog?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
META = DATA_ROOT / "track_metadata" / "track_metadata_dnase.json"

CARDIAC = ["heart_left_ventricle", "heart_right_ventricle",
           "heart_right_atrium", "heart_left_atrium"]
NONCARDIAC = ["liver", "brain", "kidney", "skeletal_muscle", "lung"]
ALL9 = CARDIAC + NONCARDIAC
IDX = {"heart_left_ventricle": 257, "heart_right_ventricle": 256,
       "heart_right_atrium": 285, "heart_left_atrium": 255,
       "liver": 260, "brain": 221, "kidney": 262,
       "skeletal_muscle": 245, "lung": 253}
N_HUMAN = 305


def auroc_from_ranks(ranks, y):
    n_p = int(y.sum()); n_n = int(y.size - n_p)
    if n_p == 0 or n_n == 0:
        return float("nan")
    return (float(ranks[y == 1].sum()) - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def load(chrom):
    tab = pq.read_table(
        DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet",
        columns=["bin_id", "dnase_tracks"])
    bin_ids = tab.column("bin_id").to_pylist()
    flat = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
        zero_copy_only=False).astype(np.float32)
    X = flat.reshape(len(bin_ids), -1)[:, :N_HUMAN]
    lab = pd.read_parquet(
        DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet")
    order = pd.DataFrame({"bin_id": bin_ids, "row": np.arange(len(bin_ids))})
    lab = lab.merge(order, on="bin_id", how="inner")
    return X[lab["row"].values], lab.drop(columns=["row"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", default="chr22")
    ap.add_argument("--out", default="revision/results/task1")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META.read_text())
    by = {int(e["track_index"]): e for e in meta}
    X, lab = load(a.chrom)
    n, T = X.shape
    print(f"{a.chrom}: X={X.shape}")

    peaks = {t: lab[f"{t}_in_peak"].values for t in ALL9}

    # --- 1. strict specificity scan --------------------------------------
    # tissue_vs_other: bins in THIS tissue only  vs  bins in any OTHER only.
    print("\n[1] strict specificity scan (tissue-only vs other-tissue-only)")
    print(f"    {'tissue':>18s} {'assumed':>7s} {'AUROC@assumed':>13s} "
          f"{'rank':>7s} | {'best col':>8s} {'AUROC':>7s}  best-col catalog name")
    spec = {}
    scans = {}
    for t in ALL9:
        others = [o for o in ALL9 if o != t]
        oth = np.zeros(n, bool)
        for o in others:
            oth |= peaks[o]
        pos = peaks[t] & ~oth
        neg = oth & ~peaks[t]
        m = pos | neg
        y = pos[m].astype(int)
        sc = np.empty(T)
        for j in range(T):
            sc[j] = auroc_from_ranks(rankdata(X[m, j]), y)
        scans[t] = sc
        j0 = IDX[t]
        rank = int((sc > sc[j0]).sum()) + 1
        best = int(np.nanargmax(sc))
        spec[t] = {"assumed": j0, "auroc_at_assumed": float(sc[j0]),
                   "rank_of_assumed": rank, "n_pos": int(pos.sum()),
                   "n_neg": int(neg.sum()), "best_col": best,
                   "auroc_at_best": float(sc[best]),
                   "best_col_name": by[best]["biosample_name"]}
        print(f"    {t:>18s} {j0:7d} {sc[j0]:13.4f} {rank:5d}/305 | "
              f"{best:8d} {sc[best]:7.4f}  {by[best]['biosample_name']}")

    # --- what tissue does col 262 like best? -----------------------------
    print("\n[1b] column 262's own specificity profile across the 9 tasks:")
    for t in ALL9:
        print(f"      {t:>18s}: {scans[t][262]:.4f}")

    # --- 2. correlation structure of col 262 -----------------------------
    print("\n[2] columns most correlated with col 262 (Spearman, all bins)")
    Rk = np.empty((n, T), dtype=np.float32)
    for j in range(T):
        Rk[:, j] = rankdata(X[:, j])
    Rk -= Rk.mean(0)
    Rk /= (np.linalg.norm(Rk, axis=0) + 1e-12)
    rho = Rk.T @ Rk[:, 262]
    ordr = np.argsort(-rho)
    top = []
    for j in ordr[:15]:
        j = int(j)
        e = by[j]
        top.append({"col": j, "rho": float(rho[j]),
                    "name": e["biosample_name"], "type": e["biosample_type"]})
        print(f"      col {j:3d}  rho={rho[j]:+.4f}  {e['biosample_name'][:40]:<40s} "
              f"{e['biosample_type']}")

    print("\n[2b] rho(262, each of the 9 assumed heads):")
    for t in ALL9:
        print(f"      {t:>18s} (col {IDX[t]:3d}): rho={rho[IDX[t]]:+.4f}")

    res = {"chrom": a.chrom, "specificity_scan": spec,
           "col262_specificity_profile": {t: float(scans[t][262]) for t in ALL9},
           "col262_top_correlated": top,
           "col262_rho_to_heads": {t: float(rho[IDX[t]]) for t in ALL9}}
    (out / f"task1c_identify_262_{a.chrom}.json").write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}/task1c_identify_262_{a.chrom}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
