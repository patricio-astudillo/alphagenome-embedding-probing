#!/usr/bin/env python
"""Step 3: Label each 128bp bin from peak files per biosample.

Output columns:
  - bin_id, chrom, start, end (carried over from embedding parquet)
  - one column per biosample: <name>_in_peak (bool)
  - aggregated counts: n_cardiac_train_in_peak, n_cardiac_heldout_in_peak,
                       n_noncardiac_in_peak
  - aggregated classes: cardiac_consistent, noncardiac_only, tissue_shared,
                        background

Cardiac-consistency threshold: present in >= ceil(n_train_cardiac / 2)
training-cardiac biosamples AND not in any noncardiac biosample.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print
from rich.table import Table

from lib.bed_utils import load_intervals, overlaps_any_fast
from lib.config import load_config
from lib.data_io import emb_path, label_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"]).resolve()
    chrom = cfg["locus"]["chrom"]

    ep = emb_path(out_dir, chrom)
    if not ep.exists():
        print(f"[red]Run step 2 first ({ep} missing).[/red]")
        return 2

    print(f"[dim]Loading embeddings from {ep}...[/dim]")
    emb_df = pd.read_parquet(ep)
    print(f"[dim]  {len(emb_df)} bins[/dim]")

    bin_starts = emb_df["start"].values.astype(np.int64)
    bin_ends = emb_df["end"].values.astype(np.int64)

    # Roles
    cardiac_train_names = [b["name"] for b in cfg["encode"]["cardiac_biosamples"]
                            if b.get("role") != "heldout"]
    cardiac_heldout_names = [b["name"] for b in cfg["encode"]["cardiac_biosamples"]
                              if b.get("role") == "heldout"]
    noncardiac_names = [b["name"] for b in cfg["encode"]["noncardiac_biosamples"]]

    peaks_dir = out_dir / "peaks" / "chrom"
    label_df = emb_df[["bin_id", "chrom", "start", "end"]].copy()

    summary_rows = []
    for name in (cardiac_train_names + cardiac_heldout_names + noncardiac_names):
        bed_path = peaks_dir / f"{name}.bed"
        ivs = load_intervals(bed_path)
        in_peak = overlaps_any_fast(bin_starts, bin_ends, ivs)
        label_df[f"{name}_in_peak"] = in_peak
        summary_rows.append({
            "biosample": name,
            "n_intervals": len(ivs),
            "n_bins_in_peak": int(in_peak.sum()),
            "frac_bins": in_peak.mean() if len(in_peak) else 0.0,
        })

    train_cols = [f"{n}_in_peak" for n in cardiac_train_names]
    held_cols = [f"{n}_in_peak" for n in cardiac_heldout_names]
    nc_cols = [f"{n}_in_peak" for n in noncardiac_names]

    label_df["n_cardiac_train_in_peak"] = (
        label_df[train_cols].sum(axis=1).astype(np.int8) if train_cols else 0)
    label_df["n_cardiac_heldout_in_peak"] = (
        label_df[held_cols].sum(axis=1).astype(np.int8) if held_cols else 0)
    label_df["n_noncardiac_in_peak"] = (
        label_df[nc_cols].sum(axis=1).astype(np.int8) if nc_cols else 0)

    n_card_train = label_df["n_cardiac_train_in_peak"]
    n_card_held = label_df["n_cardiac_heldout_in_peak"]
    n_nc = label_df["n_noncardiac_in_peak"]

    consistency_threshold = max(1, len(train_cols) // 2 + (len(train_cols) % 2))
    label_df["cardiac_consistent"] = (
        (n_card_train >= consistency_threshold) & (n_nc == 0))
    label_df["noncardiac_only"] = (
        (n_nc > 0) & (n_card_train == 0) & (n_card_held == 0))
    label_df["tissue_shared"] = (
        (n_card_train + n_card_held > 0) & (n_nc > 0))
    label_df["background"] = (
        (n_card_train == 0) & (n_card_held == 0) & (n_nc == 0))

    # Per-biosample table
    tbl1 = Table(title=f"Per-biosample peak coverage on {chrom} bins")
    for col in ["biosample", "n_intervals", "n_bins_in_peak", "frac_bins"]:
        tbl1.add_column(col, justify="right" if col != "biosample" else "left")
    for r in summary_rows:
        tbl1.add_row(r["biosample"], str(r["n_intervals"]),
                     str(r["n_bins_in_peak"]), f"{r['frac_bins']:.3%}")
    print(tbl1)

    # Aggregated classes table
    tbl2 = Table(title="Aggregated bin classes")
    tbl2.add_column("class")
    tbl2.add_column("count", justify="right")
    tbl2.add_column("% of bins", justify="right")
    n_bins = len(label_df)
    for cls in ["cardiac_consistent", "noncardiac_only", "tissue_shared",
                "background"]:
        n = int(label_df[cls].sum())
        tbl2.add_row(cls, str(n), f"{n/n_bins:.2%}")
    n_inconsistent = int(((n_card_train > 0)
                           & (n_card_train < consistency_threshold)
                           & (n_nc == 0)).sum())
    tbl2.add_row("cardiac_inconsistent", str(n_inconsistent),
                 f"{n_inconsistent/n_bins:.2%}")
    print(tbl2)
    print(f"[dim]Cardiac-consistency threshold: present in >= "
          f"{consistency_threshold} of {len(train_cols)} train cardiac "
          f"biosamples[/dim]")

    # Sanity check
    overlap_check = (label_df["cardiac_consistent"]
                     & label_df["tissue_shared"]).sum()
    if overlap_check:
        print(f"[red]LOGIC ERROR: {overlap_check} bins both cardiac_consistent "
              f"and tissue_shared[/red]")

    lp = label_path(out_dir, chrom)
    lp.parent.mkdir(parents=True, exist_ok=True)
    label_df.to_parquet(lp, index=False)
    print(f"[green]Wrote {lp}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
