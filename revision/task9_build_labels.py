#!/usr/bin/env python
"""Task 9 (prep) — build bin labels for every autosome.

Embeddings already exist for all 22 autosomes (~270 GB; ~21 h of AG inference
each, already paid for). Labels exist only for chr1/chr11/chr22. The nine ENCODE
narrowPeak files under chr22/peaks/raw/ are GENOME-WIDE -- they were only ever
*filtered* to those three chromosomes. So extending the study to all autosomes
needs no new downloads and no AlphaGenome inference: just BED filtering plus the
labelling logic, against coordinate columns we can read without touching the
3072-dim embedding column.

This deliberately reuses lib/bed_utils + the exact aggregation rules from
03_label_bins.py, because the goal is labels IDENTICAL to the published ones --
not an independent reimplementation.

VALIDATION: --validate rebuilds chr1/chr11/chr22 and diffs every label column
bit-for-bit against the existing parquets. If it reproduces those three exactly,
the same code is trustworthy on the other nineteen.

Usage:
    python revision/task9_build_labels.py --validate          # check vs published
    python revision/task9_build_labels.py --chroms all        # build the rest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib.bed_utils import load_intervals, overlaps_any_fast, restrict_bed_to_chrom

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
RAW_PEAKS = DATA_ROOT / "chr22" / "peaks" / "raw"   # genome-wide narrowPeaks

CARDIAC_TRAIN = ["heart_left_ventricle", "heart_right_ventricle"]
CARDIAC_HELDOUT = ["heart_right_atrium", "heart_left_atrium"]
NONCARDIAC = ["liver", "brain", "kidney", "skeletal_muscle", "lung"]
ALL9 = CARDIAC_TRAIN + CARDIAC_HELDOUT + NONCARDIAC

LABEL_COLS = ([f"{n}_in_peak" for n in ALL9]
              + ["n_cardiac_train_in_peak", "n_cardiac_heldout_in_peak",
                 "n_noncardiac_in_peak", "cardiac_consistent", "noncardiac_only",
                 "tissue_shared", "background"])


def raw_bed_for(name: str) -> Path:
    hits = sorted(RAW_PEAKS.glob(f"{name}_*.bed.gz"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected 1 raw bed for {name}, got {hits}")
    return hits[0]


def build_labels(chrom: str) -> pd.DataFrame:
    """Replicates 03_label_bins.py exactly, against the embedding parquet's bins."""
    ep = DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet"
    if not ep.exists():
        raise FileNotFoundError(ep)

    # Read ONLY the coordinate columns -- never the 3072-dim embedding.
    tab = pq.read_table(ep, columns=["bin_id", "chrom", "start", "end"])
    df = tab.to_pandas()
    bin_starts = df["start"].values.astype(np.int64)
    bin_ends = df["end"].values.astype(np.int64)

    chrom_dir = DATA_ROOT / chrom / "peaks" / "chrom"
    chrom_dir.mkdir(parents=True, exist_ok=True)

    label_df = df[["bin_id", "chrom", "start", "end"]].copy()
    for name in ALL9:
        bed = chrom_dir / f"{name}.bed"
        if not bed.exists():
            n = restrict_bed_to_chrom(raw_bed_for(name), chrom, bed)
            print(f"    {name:>22s}: filtered {n} peaks -> {bed.name}")
        ivs = load_intervals(bed)
        label_df[f"{name}_in_peak"] = overlaps_any_fast(bin_starts, bin_ends, ivs)

    train_cols = [f"{n}_in_peak" for n in CARDIAC_TRAIN]
    held_cols = [f"{n}_in_peak" for n in CARDIAC_HELDOUT]
    nc_cols = [f"{n}_in_peak" for n in NONCARDIAC]

    label_df["n_cardiac_train_in_peak"] = (
        label_df[train_cols].sum(axis=1).astype(np.int8))
    label_df["n_cardiac_heldout_in_peak"] = (
        label_df[held_cols].sum(axis=1).astype(np.int8))
    label_df["n_noncardiac_in_peak"] = (
        label_df[nc_cols].sum(axis=1).astype(np.int8))

    n_ct = label_df["n_cardiac_train_in_peak"]
    n_ch = label_df["n_cardiac_heldout_in_peak"]
    n_nc = label_df["n_noncardiac_in_peak"]

    # 03_label_bins: threshold = max(1, len//2 + len%2); len(train_cols)==2 -> 1
    thr = max(1, len(train_cols) // 2 + (len(train_cols) % 2))
    label_df["cardiac_consistent"] = (n_ct >= thr) & (n_nc == 0)
    label_df["noncardiac_only"] = (n_nc > 0) & (n_ct == 0) & (n_ch == 0)
    label_df["tissue_shared"] = (n_ct + n_ch > 0) & (n_nc > 0)
    label_df["background"] = (n_ct == 0) & (n_ch == 0) & (n_nc == 0)
    return label_df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["all"])
    ap.add_argument("--validate", action="store_true",
                    help="rebuild chr1/chr11/chr22 and diff against published labels")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.validate:
        print("=== VALIDATION: rebuild published chromosomes and diff ===")
        ok = True
        for chrom in ["chr22", "chr11", "chr1"]:
            print(f"\n  {chrom}")
            new = build_labels(chrom)
            old = pd.read_parquet(
                DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet")
            if len(new) != len(old):
                print(f"    ROW COUNT MISMATCH: new {len(new)} vs old {len(old)}")
                ok = False
                continue
            merged = old[["bin_id"]].merge(
                new, on="bin_id", how="left", indicator=True)
            if (merged["_merge"] != "both").any():
                print("    BIN_ID MISMATCH")
                ok = False
                continue
            for c in LABEL_COLS:
                same = np.array_equal(old[c].values, merged[c].values)
                if not same:
                    n_diff = int((old[c].values != merged[c].values).sum())
                    print(f"    DIFF {c}: {n_diff} bins")
                    ok = False
            if ok:
                print(f"    all {len(LABEL_COLS)} label columns identical "
                      f"({len(new)} bins)  OK")
        print(f"\n=== validation {'PASSED' if ok else 'FAILED'} ===")
        return 0 if ok else 1

    chroms = ([f"chr{i}" for i in range(1, 23)] if a.chroms == ["all"]
              else a.chroms)
    for chrom in chroms:
        lp = DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet"
        if lp.exists() and not a.force:
            print(f"{chrom}: labels exist, skipping (--force to rebuild)")
            continue
        print(f"\n{chrom}")
        df = build_labels(chrom)
        lp.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(lp, index=False, row_group_size=50_000)
        n_pos = int(df["cardiac_consistent"].sum())
        n_neg = int(df["noncardiac_only"].sum())
        print(f"  bins={len(df)}  cardiac_consistent={n_pos}  "
              f"noncardiac_only={n_neg}  discriminative={n_pos + n_neg}")
        print(f"  wrote {lp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
