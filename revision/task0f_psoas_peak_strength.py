#!/usr/bin/env python
"""Task 0f — is the adult skeletal-muscle (psoas) anomaly biology or peak depth?

Task 0e resolved kidney completely: with a stage-matched ADULT kidney label, head
#262 goes from 0.80 (impossible) to 0.18 (textbook) against its own peaks. Liver
too. But a NEW head misbehaves under the adult panel:

    adult skeletal muscle (psoas, head #288) vs its OWN peak negatives:
        chr22 0.597   chr11 0.677   chr1 0.700     -- all > 0.5
    (fetal skeletal muscle, head #245, was fine: 0.176 / 0.264 / 0.269)

Positives are cardiac-specific and contain NO psoas peak by construction, so a
head tracking its own tissue must score BELOW 0.5. Two explanations:

  (a) REAL SHARED BIOLOGY. Adult heart and adult skeletal muscle are both MATURE
      STRIATED MUSCLE and share a large regulatory program. The psoas head would
      then be correctly predicting accessibility at cardiac enhancers that ENCODE
      simply did not peak-call in psoas.

  (b) PEAK-SET DEPTH. Psoas has 20,236 peaks on chr1 vs 4,700-8,900 for the other
      adult tissues -- a far more permissive call set. Its own-peak negatives would
      be padded with weak peaks the head correctly scores low, pushing the mixture
      AUROC above 0.5 for a boring technical reason.

THE TEST. Stratify each head's own-peak negatives by ENCODE narrowPeak
signalValue and re-score.
    (b) predicts the AUROC falls BELOW 0.5 once restricted to STRONG peaks.
    (a) predicts it stays ABOVE 0.5 even for the strongest peaks.
Also depth-match: keep only the top-N strongest psoas peaks, N = the kidney peak
count, and re-score. The other four heads run as controls -- they should sit well
below 0.5 in every stratum.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
ADULT_RAW = DATA_ROOT / "peaks_adult" / "raw"
FETAL_RAW = DATA_ROOT / "chr22" / "peaks" / "raw"

HEADS_ADULT = {
    "kidney_adult":          262,
    "liver_adult":           229,
    "brain_adult":           221,
    "lung_adult":            253,
    "skeletal_muscle_adult": 288,   # psoas
}
# The PUBLISHED (fetal) panel. Re-run under the same strength stratification,
# because the run above showed the own-peak statistic is PEAK-DEPTH SENSITIVE
# (brain/lung/psoas all climb above 0.5 against their WEAK peaks). The Task 1
# kidney conclusion rests on this statistic, and fetal kidney has a large peak
# set -- exactly the regime where the artifact bites. So it must be re-verified
# at matched peak strength rather than assumed.
HEADS_FETAL = {
    "kidney":          262,
    "liver":           260,
    "brain":           221,
    "lung":            253,
    "skeletal_muscle": 245,
}
BIN = 128


def auroc(r, y):
    p = int(y.sum()); n = int(y.size - p)
    if p < 5 or n < 5:
        return float("nan")
    return (float(r[y == 1].sum()) - p * (p + 1) / 2.0) / (p * n)


def bin_peak_signal(name: str, chrom: str, bin_starts: np.ndarray) -> np.ndarray:
    """Max ENCODE narrowPeak signalValue over the peaks overlapping each bin.
    narrowPeak cols: chrom start end name score strand signalValue pValue qValue peak
    """
    root = ADULT_RAW if name.endswith("_adult") else FETAL_RAW
    bed = sorted(root.glob(f"{name}_*.bed.gz"))[0]
    sig = np.zeros(len(bin_starts), dtype=np.float32)
    order = np.argsort(bin_starts)
    bs_sorted = bin_starts[order]
    with gzip.open(bed, "rt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 7 or p[0] != chrom:
                continue
            s, e = int(p[1]), int(p[2])          # 0-based half-open
            try:
                v = float(p[6])
            except ValueError:
                continue
            # bin [bs, bs+127] (1-based) overlaps [s, e) iff s-126 <= bs <= e
            lo = np.searchsorted(bs_sorted, s - (BIN - 2), side="left")
            hi = np.searchsorted(bs_sorted, e, side="right")
            if hi > lo:
                np.maximum.at(sig, order[lo:hi], v)
    return sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--panel", default="five")
    ap.add_argument("--labels", default="adult", choices=["adult", "fetal"],
                    help="adult = contrast A (stage-matched); "
                         "fetal = contrast B (the PUBLISHED setup)")
    ap.add_argument("--out", default="revision/results/task0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {}
    HEADS = HEADS_ADULT if a.labels == "adult" else HEADS_FETAL
    CONTRAST = "A" if a.labels == "adult" else "B"
    # reference head for depth-matching: kidney, in whichever panel we are in
    REF = "kidney_adult" if a.labels == "adult" else "kidney"

    for chrom in a.chroms:
        pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
        if not pp.exists():
            continue
        print(f"\n{'='*98}\n{chrom}\n{'='*98}")
        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
        tab = pq.read_table(pp, columns=["bin_id", "dnase_tracks"])
        bids = tab.column("bin_id").to_pylist()
        T = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
            zero_copy_only=False).astype(np.float32).reshape(len(bids), -1)[:, :305]
        o = pd.DataFrame({"bin_id": bids, "r": np.arange(len(bids))})
        L = lab.merge(o, on="bin_id", how="inner").reset_index(drop=True)
        T = T[L["r"].values]

        pos = L[f"{CONTRAST}_pos_{a.panel}"].values
        neg = L[f"{CONTRAST}_neg_{a.panel}"].values
        starts = L["start"].values.astype(np.int64)

        print(f"  contrast {CONTRAST} ({a.labels} labels): "
              f"pos={int(pos.sum())}  neg={int(neg.sum())}")
        print(f"\n  {'head':>22s} {'trk':>4s} {'stratum':>16s} {'n_neg':>7s} "
              f"{'AUROC':>7s}  {'mean sig(head)':>14s}  verdict")
        cr = {}
        peak_counts = {}
        for name, trk in HEADS.items():
            s = T[:, trk]
            own = L[f"{name}_in_peak"].values
            sig = bin_peak_signal(name, chrom, starts)
            own_neg = neg & own
            peak_counts[name] = int(own_neg.sum())

            vals = sig[own_neg]
            if vals.size < 50:
                continue
            qs = np.percentile(vals, [20, 40, 60, 80])
            strata = {
                "Q1 weakest": vals <= qs[0],
                "Q2": (vals > qs[0]) & (vals <= qs[1]),
                "Q3": (vals > qs[1]) & (vals <= qs[2]),
                "Q4": (vals > qs[2]) & (vals <= qs[3]),
                "Q5 strongest": vals > qs[3],
            }
            neg_idx = np.flatnonzero(own_neg)
            rows = {}
            for lbl, m in strata.items():
                sel = neg_idx[m]
                keep = np.zeros(len(L), bool)
                keep[sel] = True
                mm = pos | keep
                y = pos[mm].astype(int)
                v = auroc(rankdata(s[mm]), y)
                rows[lbl] = {"n_neg": int(sel.size), "auroc": float(v),
                             "mean_head_signal": float(s[sel].mean())}
                flag = "OK (<0.5)" if v < 0.5 else "STILL >0.5"
                print(f"  {name:>22s} {trk:4d} {lbl:>16s} {sel.size:7d} "
                      f"{v:7.4f}  {s[sel].mean():14.3f}  {flag}")
            rows["cardiac_positives_mean_head_signal"] = float(s[pos].mean())
            cr[name] = rows
            print(f"  {'':22s} {'':4s} {'cardiac positives':>16s} "
                  f"{int(pos.sum()):7d} {'':7s}  {s[pos].mean():14.3f}")
            print()

        # ---- DEPTH-MATCHED: every head cut to its N strongest own-peaks, with a
        # common N, so no head is judged on a deeper/shallower call set than
        # another. This is the strength-controlled version of the own-peak
        # statistic -- the one Task 1's conclusion actually needs.
        n_target = min(v for v in peak_counts.values() if v > 0)
        print(f"  DEPTH-MATCHED: every head cut to its {n_target} STRONGEST "
              f"own-peaks (common N = smallest peak set)")
        print(f"    {'head':>22s} {'trk':>4s} {'AUROC':>7s}  verdict")
        dm = {}
        for name, trk in HEADS.items():
            s = T[:, trk]
            own = L[f"{name}_in_peak"].values
            sig = bin_peak_signal(name, chrom, starts)
            idx = np.flatnonzero(neg & own)
            if idx.size < n_target:
                continue
            top = idx[np.argsort(-sig[idx])[:n_target]]
            keep = np.zeros(len(L), bool); keep[top] = True
            mm = pos | keep
            y = pos[mm].astype(int)
            v = auroc(rankdata(s[mm]), y)
            flag = "OK (<0.5)" if v < 0.5 else "STILL >0.5  <-- ANOMALY"
            dm[name] = {"n_neg": int(n_target), "auroc": float(v)}
            print(f"    {name:>22s} {trk:4d} {v:7.4f}  {flag}")

        rep[chrom] = {"peak_counts": peak_counts, "strata": cr,
                      "depth_matched": dm, "depth_match_n": int(n_target)}
        del T

    (out / f"task0f_peak_strength_{a.labels}.json").write_text(
        json.dumps(rep, indent=2))
    print(f"\n{'='*98}\nREADING IT\n{'='*98}")
    if a.labels == "adult":
        print("  The DEPTH-MATCHED block is the statistic that matters: every head")
        print("  judged on an equally deep peak set. All heads < 0.5 there = the")
        print("  adult panel is clean.")
    else:
        print("  THIS IS THE RE-VERIFICATION OF TASK 1. The own-peak statistic is")
        print("  peak-depth sensitive (deep call sets inflate it), and fetal kidney")
        print("  has a deep call set. So the kidney anomaly must be re-checked at")
        print("  MATCHED peak strength:")
        print("    kidney STILL >0.5 when depth-matched -> the Task 1 conclusion")
        print("      holds: an adult head scored against a fetal label genuinely")
        print("      inverts, and it is not a peak-depth artifact.")
        print("    kidney FALLS <0.5 when depth-matched -> Task 1 was wrong; the")
        print("      Figure 3B anomaly is peak depth, not developmental stage, and")
        print("      I must retract that explanation.")
    print(f"\nwrote {out}/task0f_peak_strength_{a.labels}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
