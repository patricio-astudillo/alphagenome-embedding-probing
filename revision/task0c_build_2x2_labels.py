#!/usr/bin/env python
"""Build the 2x2 (tissue x developmental stage) label sets.

The published contrast is confounded: every positive is adult heart (LV 40 y,
RV 66 y), every negative is fetal tissue (59-113 d). Adding an ADULT non-cardiac
panel fills the empty cell and lets tissue be separated from stage.

Four contrasts, all on bins we already have embeddings for:

  A  adult cardiac  vs  adult non-cardiac   <- STAGE-MATCHED. The clean claim.
  B  adult cardiac  vs  fetal non-cardiac   <- the PUBLISHED (confounded) contrast
  C  fetal cardiac  vs  fetal non-cardiac   <- stage-matched, fetal side
  D  fetal cardiac  vs  adult non-cardiac   <- the reverse cross

  cardiac (adult) = heart_left_ventricle (40 y) + heart_right_ventricle (66 y)
                    -- the two TRAIN biosamples, exactly as published
  cardiac (fetal) = heart_left_atrium (101 d) -- the only fetal cardiac sample

Two negative panels:
  five    : liver, brain, kidney, skeletal_muscle, lung  (published breadth;
            liver and skeletal muscle are anatomical SUBSTITUTIONS on the adult
            side -- right lobe of liver, psoas muscle)
  strict3 : brain, kidney, lung only -- the three organs where the adult sample
            has the IDENTICAL ontology CURIE as the fetal one, so nothing is
            substituted and only life stage differs

Both are built. If they agree, the substitutions are harmless. If they disagree,
strict3 is the one to report.

Reuses lib/bed_utils (same overlap rule as 03_label_bins.py) so the new labels are
constructed identically to the published ones. Writes
    <chrom>/labels/<chrom>_2x2_labels.parquet
leaving the published labels untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib.bed_utils import load_intervals, overlaps_any_fast, restrict_bed_to_chrom

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
FETAL_RAW = DATA_ROOT / "chr22" / "peaks" / "raw"       # genome-wide narrowPeaks
ADULT_RAW = DATA_ROOT / "peaks_adult" / "raw"

CARDIAC_ADULT = ["heart_left_ventricle", "heart_right_ventricle"]   # 40 y, 66 y
CARDIAC_FETAL = ["heart_left_atrium"]                                # 101 d
CARDIAC_OTHER = ["heart_right_atrium"]                               # 51 y, held out

NC_FETAL = ["liver", "brain", "kidney", "skeletal_muscle", "lung"]
NC_ADULT = ["liver_adult", "brain_adult", "kidney_adult",
            "skeletal_muscle_adult", "lung_adult"]

PANELS = {
    "five":    {"fetal": NC_FETAL,
                "adult": NC_ADULT},
    "strict3": {"fetal": ["brain", "kidney", "lung"],
                "adult": ["brain_adult", "kidney_adult", "lung_adult"]},
}


def raw_bed(name: str) -> Path:
    root = ADULT_RAW if name.endswith("_adult") else FETAL_RAW
    hits = sorted(root.glob(f"{name}_*.bed.gz"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected 1 raw bed for {name}, got {hits}")
    return hits[0]


def in_peak(chrom: str, name: str, bs: np.ndarray, be: np.ndarray) -> np.ndarray:
    cdir = DATA_ROOT / chrom / ("peaks_adult" if name.endswith("_adult")
                                else "peaks") / "chrom"
    cdir.mkdir(parents=True, exist_ok=True)
    bed = cdir / f"{name}.bed"
    if not bed.exists():
        n = restrict_bed_to_chrom(raw_bed(name), chrom, bed)
        print(f"    {name:>24s}: {n:7d} peaks on {chrom}")
    return overlaps_any_fast(bs, be, load_intervals(bed))


def build(chrom: str) -> pd.DataFrame:
    ep = DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet"
    df = pq.read_table(ep, columns=["bin_id", "chrom", "start", "end"]).to_pandas()
    bs = df["start"].values.astype(np.int64)
    be = df["end"].values.astype(np.int64)

    out = df[["bin_id", "chrom", "start", "end"]].copy()
    all_names = CARDIAC_ADULT + CARDIAC_FETAL + CARDIAC_OTHER + NC_FETAL + NC_ADULT
    for name in all_names:
        out[f"{name}_in_peak"] = in_peak(chrom, name, bs, be)

    card_ad = out[[f"{n}_in_peak" for n in CARDIAC_ADULT]].sum(axis=1).values
    card_fe = out[[f"{n}_in_peak" for n in CARDIAC_FETAL]].sum(axis=1).values
    card_any = out[[f"{n}_in_peak" for n in
                    CARDIAC_ADULT + CARDIAC_FETAL + CARDIAC_OTHER]
                   ].sum(axis=1).values

    for panel, spec in PANELS.items():
        nc_f = out[[f"{n}_in_peak" for n in spec["fetal"]]].sum(axis=1).values
        nc_a = out[[f"{n}_in_peak" for n in spec["adult"]]].sum(axis=1).values
        out[f"n_nc_fetal_{panel}"] = nc_f.astype(np.int8)
        out[f"n_nc_adult_{panel}"] = nc_a.astype(np.int8)

        # A: adult cardiac vs adult non-cardiac  (STAGE-MATCHED)
        out[f"A_pos_{panel}"] = (card_ad >= 1) & (nc_a == 0)
        out[f"A_neg_{panel}"] = (nc_a > 0) & (card_any == 0)
        # B: adult cardiac vs fetal non-cardiac  (PUBLISHED, confounded)
        out[f"B_pos_{panel}"] = (card_ad >= 1) & (nc_f == 0)
        out[f"B_neg_{panel}"] = (nc_f > 0) & (card_any == 0)
        # C: fetal cardiac vs fetal non-cardiac  (stage-matched, fetal)
        out[f"C_pos_{panel}"] = (card_fe >= 1) & (nc_f == 0)
        out[f"C_neg_{panel}"] = (nc_f > 0) & (card_any == 0)
        # D: fetal cardiac vs adult non-cardiac  (reverse cross)
        out[f"D_pos_{panel}"] = (card_fe >= 1) & (nc_a == 0)
        out[f"D_neg_{panel}"] = (nc_a > 0) & (card_any == 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+",
                    default=[f"chr{i}" for i in range(1, 23)])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    summary = {}
    for chrom in a.chroms:
        lp = DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet"
        if lp.exists() and not a.force:
            print(f"{chrom}: exists, skipping (--force to rebuild)")
            continue
        print(f"\n{chrom}")
        df = build(chrom)
        lp.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(lp, index=False, row_group_size=50_000)

        s = {}
        for panel in PANELS:
            for c in "ABCD":
                p = int(df[f"{c}_pos_{panel}"].sum())
                n = int(df[f"{c}_neg_{panel}"].sum())
                s[f"{c}_{panel}"] = {"n_pos": p, "n_neg": n}
        summary[chrom] = s
        print(f"  {'contrast':>14s} {'panel':>8s} {'n_pos':>8s} {'n_neg':>8s}")
        for panel in PANELS:
            for c, lbl in [("A", "adult-v-adult"), ("B", "adult-v-fetal"),
                           ("C", "fetal-v-fetal"), ("D", "fetal-v-adult")]:
                k = f"{c}_{panel}"
                print(f"  {lbl:>14s} {panel:>8s} {s[k]['n_pos']:8d} "
                      f"{s[k]['n_neg']:8d}")
        print(f"  wrote {lp}")

    if summary:
        d = Path("revision/results/task0"); d.mkdir(parents=True, exist_ok=True)
        (d / "task0c_2x2_label_counts.json").write_text(json.dumps(summary, indent=2))
        print(f"\nwrote {d}/task0c_2x2_label_counts.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
