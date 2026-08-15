#!/usr/bin/env python
"""Task 0e — finish the kidney story. My Task 1 prediction only half-held.

CONFIRMED by task0d: AG head #262 is a faithful ADULT kidney head.
    self-ID vs FETAL kidney label : AUROC 0.77, rank 288-294 / 305
    self-ID vs ADULT kidney label : AUROC 0.987, rank  40-58 / 305
Swap the label's life stage and the head goes from near-worst to near-best. The
stage-mismatch diagnosis is confirmed.

NOT CONFIRMED: I predicted head #262 would fall BELOW 0.5 against a cardiac
label once stage was matched. It fell a long way (chr1 strict3: 0.822 -> 0.585)
but stayed above 0.5. So stage explains most of the Figure 3B anomaly, not all.

WHY THAT MIGHT BE, AND THE TEST. Contrast A's negatives are ALL adult non-cardiac
tissues; only a fraction are kidney peaks. At adult-brain-only or adult-lung-only
negatives the kidney head is legitimately LOW, which pushes the mixture AUROC up.
The sharp test is the Task 1b decomposition, now on adult labels: score head #262
on positives vs the negatives that are ITS OWN (adult kidney) peaks. A head that
tracks its own tissue MUST score below 0.5 there, because positives are
cardiac-specific and contain no kidney peak by construction.

Run for every adult head we have a label for, so kidney is judged against its
peers rather than in isolation.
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

# adult non-cardiac biosample -> AG DNase head at the SAME ontology CURIE
ADULT_HEADS = {
    "brain_adult":           (221, "UBERON:0000955", "AG head is EMBRYONIC"),
    "kidney_adult":          (262, "UBERON:0002113", "AG head is ADULT (match)"),
    "lung_adult":            (253, "UBERON:0002048", "AG head is EMBRYONIC"),
    "liver_adult":           (229, "UBERON:0001114", "AG head is ADULT (match)"),
    "skeletal_muscle_adult": (288, "UBERON:0008450", "AG head is ADULT (match)"),
}
FETAL_HEADS = {
    "brain": 221, "kidney": 262, "lung": 253, "liver": 260,
    "skeletal_muscle": 245,
}


def auroc(r, y):
    p = int(y.sum()); n = int(y.size - p)
    if p < 5 or n < 5:
        return float("nan")
    return (float(r[y == 1].sum()) - p * (p + 1) / 2.0) / (p * n)


def boot(s, y, nb=500, seed=0):
    rng = np.random.default_rng(seed)
    sp, sn = s[y == 1], s[y == 0]
    if sp.size < 5 or sn.size < 5:
        return float("nan"), float("nan")
    o = np.empty(nb)
    for b in range(nb):
        bp = rng.choice(sp, sp.size, True); bn = rng.choice(sn, sn.size, True)
        sc = np.concatenate([bp, bn])
        yy = np.concatenate([np.ones(bp.size, int), np.zeros(bn.size, int)])
        o[b] = auroc(rankdata(sc), yy)
    return tuple(float(v) for v in np.percentile(o, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--panel", default="five", choices=["five", "strict3"])
    ap.add_argument("--out", default="revision/results/task0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {int(e["track_index"]): e for e in json.loads(META.read_text())}
    rep = {}

    for chrom in a.chroms:
        pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
        if not pp.exists():
            print(f"{chrom}: no predict tensor, skipping")
            continue
        print(f"\n{'='*94}\n{chrom}  (panel={a.panel})\n{'='*94}")
        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
        tab = pq.read_table(pp, columns=["bin_id", "dnase_tracks"])
        bids = tab.column("bin_id").to_pylist()
        T = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
            zero_copy_only=False).astype(np.float32).reshape(len(bids), -1)[:, :305]
        o = pd.DataFrame({"bin_id": bids, "r": np.arange(len(bids))})
        L = lab.merge(o, on="bin_id", how="inner")
        T = T[L["r"].values]

        # contrast A: adult cardiac vs adult non-cardiac (stage-matched)
        pos = L[f"A_pos_{a.panel}"].values
        neg = L[f"A_neg_{a.panel}"].values
        y_all = pos.astype(int)
        m_all = pos | neg

        heads = (ADULT_HEADS if a.panel == "five"
                 else {k: v for k, v in ADULT_HEADS.items()
                       if k in ("brain_adult", "kidney_adult", "lung_adult")})

        print(f"  contrast A: pos={int(pos.sum())}, neg={int(neg.sum())}")
        print(f"\n  {'head':>24s} {'AGtrk':>5s} {'overall':>8s} "
              f"{'vs OWN-peak negs':>17s} {'95% CI':>16s} {'n_own':>7s}  note")
        r = {}
        for name, (trk, curie, note) in heads.items():
            s = T[:, trk]
            a_all = auroc(rankdata(s[m_all]), y_all[m_all])

            own = L[f"{name}_in_peak"].values
            m_own = pos | (neg & own)          # positives vs THIS head's own peaks
            y_own = pos[m_own].astype(int)
            a_own = auroc(rankdata(s[m_own]), y_own)
            lo, hi = boot(s[m_own], y_own)
            n_own = int((neg & own).sum())

            flag = "OK (<0.5)" if a_own < 0.5 else "STILL >0.5"
            r[name] = {"ag_track": trk, "auroc_overall_A": a_all,
                       "auroc_vs_own_peak_negs": a_own, "ci95": [lo, hi],
                       "n_own_peak_negs": n_own, "note": note, "verdict": flag}
            print(f"  {name:>24s} {trk:5d} {a_all:8.4f} {a_own:17.4f} "
                  f"[{lo:.3f},{hi:.3f}] {n_own:7d}  {note} -> {flag}")

        # the same decomposition on the PUBLISHED fetal labels, for contrast
        print(f"\n  --- same decomposition, FETAL labels (the published setup) ---")
        posB = L[f"B_pos_{a.panel}"].values
        negB = L[f"B_neg_{a.panel}"].values
        rf = {}
        for name, trk in FETAL_HEADS.items():
            if a.panel == "strict3" and name not in ("brain", "kidney", "lung"):
                continue
            s = T[:, trk]
            own = L[f"{name}_in_peak"].values
            m_own = posB | (negB & own)
            y_own = posB[m_own].astype(int)
            a_own = auroc(rankdata(s[m_own]), y_own)
            n_own = int((negB & own).sum())
            flag = "OK (<0.5)" if a_own < 0.5 else "STILL >0.5"
            rf[name] = {"ag_track": trk, "auroc_vs_own_peak_negs": a_own,
                        "n_own_peak_negs": n_own, "verdict": flag}
            print(f"  {name:>24s} {trk:5d} {'':8s} {a_own:17.4f} "
                  f"{'':16s} {n_own:7d}  -> {flag}")

        rep[chrom] = {"adult": r, "fetal": rf}
        del T

    (out / f"task0e_kidney_decomposition_{a.panel}.json").write_text(
        json.dumps(rep, indent=2))
    print(f"\n{'='*94}\nREADING IT\n{'='*94}")
    print("  A head that genuinely tracks its own tissue MUST score < 0.5 against")
    print("  its OWN-peak negatives: the positives are cardiac-specific and contain")
    print("  no peak of that tissue by construction.")
    print("  If adult-kidney (#262) is now < 0.5 vs adult-kidney-peak negatives,")
    print("  the head is behaving and the Figure 3B anomaly is FULLY explained by")
    print("  the fetal/adult label mismatch.")
    print("  If it is STILL > 0.5, stage is only part of the story and something")
    print("  else is elevating that head at cardiac chromatin.")
    print(f"\nwrote {out}/task0e_kidney_decomposition_{a.panel}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
