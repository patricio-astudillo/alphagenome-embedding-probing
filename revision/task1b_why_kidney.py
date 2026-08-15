#!/usr/bin/env python
"""Task 1b — why does the kidney head win?

Task 1a reproduced the published Figure 3B AUROCs exactly, so the numbers are
right and the published *explanation* ("kidney cleanly identifies negatives")
is what has to be wrong -- as Reviewer 1 says, a head that marks negatives
scores BELOW 0.5 under raw-score ranking, as brain/muscle/lung do.

Label construction (from lib/tasks.py + 03_label_bins.py):
    positive = cardiac_consistent = (>=1 of 2 cardiac train biosamples in peak)
                                    AND (n_noncardiac_in_peak == 0)
    negative = noncardiac_only    = (>=1 noncardiac in peak) AND (no cardiac)

So positives have NO kidney peak by construction, and negatives are a MIXTURE:
some are kidney peaks, most may not be. The overall AUROC is a mixture over
that composition. We decompose it.

Tests
  A. Column-space sanity: is the local model's 384-wide DNase output aligned
     with the 305-track human catalog on columns 0..304? (What are 305..383?)
  B. Negative-set composition: which non-cardiac tissues actually populate the
     negatives.
  C. Decomposed AUROC: for each head, positives vs (negatives that ARE that
     head's own peaks) and positives vs (negatives that are NOT).
     A head that genuinely tracks its own tissue must score < 0.5 on the first.
  D. Generic-accessibility hypothesis. Correlate each head's raw signal with
       (a) n_biosamples_with_peak at the bin (0..9)  -- generic openness
       (b) promoter / CpG-island overlap
       (c) peak width
     Is kidney behaving as an openness proxy rather than a tissue-specific one?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
META = DATA_ROOT / "track_metadata" / "track_metadata_dnase.json"

CARDIAC_TRAIN = ["heart_left_ventricle", "heart_right_ventricle"]
CARDIAC_HELDOUT = ["heart_right_atrium", "heart_left_atrium"]
NONCARDIAC = ["liver", "brain", "kidney", "skeletal_muscle", "lung"]
ALL9 = CARDIAC_TRAIN + CARDIAC_HELDOUT + NONCARDIAC

IDX = {"heart_left_ventricle": 257, "heart_right_ventricle": 256,
       "heart_right_atrium": 285, "heart_left_atrium": 255,
       "liver": 260, "brain": 221, "kidney": 262,
       "skeletal_muscle": 245, "lung": 253}


def auroc_from_ranks(ranks, y):
    n_p = int(y.sum()); n_n = int(y.size - n_p)
    if n_p == 0 or n_n == 0:
        return float("nan")
    return (float(ranks[y == 1].sum()) - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def auroc(scores, y):
    return auroc_from_ranks(rankdata(scores), y)


def boot_ci(scores, y, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    sp, sn = scores[y == 1], scores[y == 0]
    if sp.size == 0 or sn.size == 0:
        return (float("nan"),) * 2
    o = np.empty(n_boot)
    for b in range(n_boot):
        bp = rng.choice(sp, sp.size, True); bn = rng.choice(sn, sn.size, True)
        sc = np.concatenate([bp, bn])
        yy = np.concatenate([np.ones(bp.size, int), np.zeros(bn.size, int)])
        o[b] = auroc_from_ranks(rankdata(sc), yy)
    return tuple(np.percentile(o, [2.5, 97.5]))


def load(chrom):
    tab = pq.read_table(DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet",
                        columns=["bin_id", "dnase_tracks"])
    bin_ids = tab.column("bin_id").to_pylist()
    flat = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
        zero_copy_only=False).astype(np.float32)
    X = flat.reshape(len(bin_ids), -1)
    lab = pd.read_parquet(DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet")
    order = pd.DataFrame({"bin_id": bin_ids, "row": np.arange(len(bin_ids))})
    lab = lab.merge(order, on="bin_id", how="inner")
    X = X[lab["row"].values]
    return X, lab.drop(columns=["row"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--out", default="revision/results/task1")
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    rep = {}

    for chrom in args.chroms:
        print(f"\n{'='*74}\n{chrom}\n{'='*74}")
        X, lab = load(chrom)
        keep = (lab["cardiac_consistent"] | lab["noncardiac_only"]).values
        y = lab["cardiac_consistent"].values.astype(int)[keep]
        Xk = X[keep]
        labk = lab[keep].reset_index(drop=True)
        R = {}

        # --- A. column-space sanity -------------------------------------
        human, extra = X[:, :305], X[:, 305:]
        A = {"n_cols": int(X.shape[1]),
             "cols_0_304_mean": float(human.mean()),
             "cols_0_304_frac_allzero": float((human.max(0) == 0).mean()),
             "cols_305_383_mean": float(extra.mean()),
             "cols_305_383_frac_allzero": float((extra.max(0) == 0).mean()),
             "cols_305_383_n": int(extra.shape[1])}
        print(f"[A] cols 0-304  mean={A['cols_0_304_mean']:.4f} "
              f"all-zero frac={A['cols_0_304_frac_allzero']:.3f}")
        print(f"    cols 305-383 (n={A['cols_305_383_n']}) mean="
              f"{A['cols_305_383_mean']:.4f} all-zero frac="
              f"{A['cols_305_383_frac_allzero']:.3f}")
        R["column_space"] = A

        # --- B. negative-set composition --------------------------------
        neg = labk[y == 0]
        comp = {t: int(neg[f"{t}_in_peak"].sum()) for t in NONCARDIAC}
        n_neg = len(neg)
        print(f"\n[B] negatives n={n_neg}; which non-cardiac tissue has the peak:")
        for t, c in sorted(comp.items(), key=lambda kv: -kv[1]):
            print(f"      {t:>18s}: {c:6d}  ({100*c/n_neg:5.1f}% of negatives)")
        R["negative_composition"] = {"n_neg": n_neg, "counts": comp,
                                     "frac": {t: c / n_neg for t, c in comp.items()}}

        # --- C. decomposed AUROC ----------------------------------------
        print(f"\n[C] decomposed AUROC (positives n={int(y.sum())}):")
        print(f"    {'head':>18s} {'overall':>9s} {'vs OWN-peak negs':>18s} "
              f"{'vs NON-own negs':>17s}   {'n_own':>6s}")
        dec = {}
        for t in ALL9:
            j = IDX[t]
            s = Xk[:, j]
            overall = auroc(s, y)
            if t in NONCARDIAC:
                own = labk[f"{t}_in_peak"].values
                m_own = (y == 1) | ((y == 0) & own)      # pos vs own-peak negs
                m_non = (y == 1) | ((y == 0) & ~own)     # pos vs non-own negs
                a_own = auroc(s[m_own], y[m_own])
                a_non = auroc(s[m_non], y[m_non])
                lo_o, hi_o = boot_ci(s[m_own], y[m_own])
                n_own = int(((y == 0) & own).sum())
                print(f"    {t:>18s} {overall:9.4f} {a_own:9.4f} "
                      f"[{lo_o:.3f},{hi_o:.3f}] {a_non:17.4f}   {n_own:6d}")
                dec[t] = {"overall": overall, "vs_own_peak_negs": a_own,
                          "vs_own_peak_negs_ci95": [lo_o, hi_o],
                          "vs_non_own_negs": a_non, "n_own_peak_negs": n_own}
            else:
                print(f"    {t:>18s} {overall:9.4f} {'(cardiac)':>18s}")
                dec[t] = {"overall": overall}
        R["decomposed"] = dec

        # --- D. generic-accessibility hypothesis ------------------------
        n_open = lab[[f"{t}_in_peak" for t in ALL9]].sum(axis=1).values.astype(int)
        n_open_k = n_open[keep]
        print(f"\n[D] generic-openness: Spearman(head raw signal, "
              f"n_of_9_biosamples_with_peak), all bins")
        gen = {}
        for t in ALL9:
            j = IDX[t]
            rho_all = spearmanr(X[:, j], n_open).statistic
            rho_keep = spearmanr(Xk[:, j], n_open_k).statistic
            gen[t] = {"spearman_all_bins": float(rho_all),
                      "spearman_disc_bins": float(rho_keep)}
            print(f"      {t:>18s}  rho(all bins)={rho_all:+.3f}   "
                  f"rho(disc bins)={rho_keep:+.3f}")
        R["generic_openness"] = gen

        # mean signal in pos / neg, per head -- the direction check
        print(f"\n[D2] mean raw signal  positives vs negatives:")
        ms = {}
        for t in ALL9:
            j = IDX[t]
            mp, mn = float(Xk[y == 1, j].mean()), float(Xk[y == 0, j].mean())
            ms[t] = {"mean_pos": mp, "mean_neg": mn, "ratio": mp / mn if mn else None}
            print(f"      {t:>18s}  pos={mp:7.4f}  neg={mn:7.4f}  "
                  f"pos/neg={mp/mn:5.2f}")
        R["mean_signal"] = ms

        rep[chrom] = R
        del X, Xk

    (out_dir / "task1b_why_kidney.json").write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {out_dir/'task1b_why_kidney.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
