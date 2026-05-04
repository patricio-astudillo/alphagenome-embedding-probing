#!/usr/bin/env python
"""Phase E step 2 (multi-biosample): label chr bins with held-out
biosample peak overlaps.

For each biosample in holdout_biosamples.yaml (or one passed via
--biosample), read the per-biosample BED (from peaks_holdout/<name>/chrom/)
and write an augmented label parquet with column <name>_peak. One parquet
per biosample.

Usage:
  # All biosamples
  python phase_e_02_label_holdout_bins.py --config configs/config_chr22.yaml

  # Single biosample
  python phase_e_02_label_holdout_bins.py --config configs/config_chr22.yaml \\
      --biosample substantia_nigra
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from rich import print
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from lib.bed_utils import load_intervals, overlaps_any_fast
from lib.config import load_config
from lib.data_io import write_safe_parquet

sys.path.insert(0, str(Path(__file__).parent / "phase_e"))
from holdout_manifest import iter_biosamples


def label_one_biosample(biosample: dict, chrom: str, out_dir: Path,
                          label_df: pd.DataFrame) -> dict | None:
    """Label bins for a single biosample. Returns a summary dict or None."""
    name = biosample["name"]
    bed_path = out_dir / "peaks_holdout" / name / "chrom" / f"{name}.bed"
    out_label_path = out_dir / "labels" / f"{chrom}_{name}_holdout_labels.parquet"

    print(f"\n[bold]── {name} ──[/bold]")
    if not bed_path.exists():
        print(f"[red]{bed_path} missing. Run phase_e_01 with --biosample "
              f"{name} first.[/red]")
        return None

    print(f"[dim]Loading {name} peaks from {bed_path}...[/dim]")
    intervals = load_intervals(bed_path)
    print(f"[dim]  {len(intervals)} peaks on {chrom}[/dim]")
    if len(intervals) == 0:
        print(f"[red]No peaks on {chrom} for {name} — skipping.[/red]")
        return None

    print(f"[dim]Computing overlaps...[/dim]")
    starts = label_df["start"].values
    ends = label_df["end"].values
    has_peak = overlaps_any_fast(starts, ends, intervals)
    n_pos = int(has_peak.sum())
    pct = 100 * n_pos / len(label_df)
    print(f"[green]Bins overlapping {name} peak: "
          f"{n_pos} / {len(label_df)} ({pct:.2f}%)[/green]")

    out_df = label_df[["bin_id", "chrom", "start", "end"]].copy()
    out_df[f"{name}_peak"] = has_peak
    write_safe_parquet(out_df, out_label_path)
    print(f"[green]Wrote {out_label_path}[/green]")

    # Cross-tab with cardiac_consistent / noncardiac_only (a useful
    # diagnostic — shows whether the held-out biosample's peaks fall
    # preferentially in cardiac-consistent vs noncardiac-only bins of the
    # main task).
    if "cardiac_consistent" in label_df.columns:
        cardiac = label_df["cardiac_consistent"].values.astype(bool)
        noncardiac = label_df["noncardiac_only"].values.astype(bool)

        n_in_cardiac = int((has_peak & cardiac).sum())
        n_in_noncardiac = int((has_peak & noncardiac).sum())
        n_in_other = int((has_peak & ~cardiac & ~noncardiac).sum())

        n_cardiac_total = int(cardiac.sum())
        n_noncardiac_total = int(noncardiac.sum())
        n_other_total = int((~cardiac & ~noncardiac).sum())

        rate_in_cardiac = n_in_cardiac / max(1, n_cardiac_total)
        rate_in_noncardiac = n_in_noncardiac / max(1, n_noncardiac_total)
        rate_in_other = n_in_other / max(1, n_other_total)

        print(f"[dim]Cross-tab with cardiac_consistent / noncardiac_only:[/dim]")
        print(f"[dim]                          {name}+   total       rate[/dim]")
        print(f"[dim]  cardiac_consistent:      {n_in_cardiac:>6}  "
              f"{n_cardiac_total:>6}  {rate_in_cardiac:.3f}[/dim]")
        print(f"[dim]  noncardiac_only:         {n_in_noncardiac:>6}  "
              f"{n_noncardiac_total:>6}  {rate_in_noncardiac:.3f}[/dim]")
        print(f"[dim]  other:                   {n_in_other:>6}  "
              f"{n_other_total:>6}  {rate_in_other:.3f}[/dim]")

        if rate_in_cardiac > 2 * rate_in_noncardiac:
            verdict = (f"[green]Strong cardiac enrichment "
                        f"({rate_in_cardiac / max(1e-6, rate_in_noncardiac):.1f}x). "
                        f"E.1 transfer should work.[/green]")
        elif rate_in_cardiac > rate_in_noncardiac:
            verdict = (f"[yellow]Modest cardiac enrichment "
                        f"({rate_in_cardiac / max(1e-6, rate_in_noncardiac):.1f}x). "
                        f"Some shared signal with cardiac.[/yellow]")
        else:
            verdict = (f"[red]No or inverse cardiac enrichment. E.1 (cardiac→{name}) "
                        f"transfer may fail; E.2 (fresh probe on {name}) is the test.[/red]")
        print(verdict)

    return {
        "name": name,
        "n_peaks_in_chrom": int(len(intervals)),
        "n_pos_bins": n_pos,
        "n_total_bins": len(label_df),
        "label_path": str(out_label_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--biosample", default=None,
                    help="Specific biosample name from manifest. "
                         "Default: iterate all in manifest.")
    ap.add_argument("--manifest", default=None,
                    help="Path to holdout_biosamples.yaml.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    chrom = cfg["locus"]["chrom"]
    out_dir = Path(cfg["output_dir"]).resolve()

    label_path = out_dir / "labels" / f"{chrom}_bin_labels.parquet"
    if not label_path.exists():
        print(f"[red]{label_path} missing. The base pipeline labels are "
              f"required.[/red]")
        return 2

    print(f"[bold]Phase E step 2 (multi-biosample)[/bold]")
    print(f"[dim]chromosome: {chrom}[/dim]")
    print(f"[dim]Loading existing {chrom} bin labels...[/dim]")
    label_df = pd.read_parquet(label_path)
    print(f"[dim]  {len(label_df)} bins[/dim]")

    biosamples = iter_biosamples(args.biosample,
                                    Path(args.manifest) if args.manifest
                                    else None)
    print(f"[dim]biosamples: {len(biosamples)} from manifest[/dim]")

    results = []
    for biosample in biosamples:
        res = label_one_biosample(biosample, chrom, out_dir, label_df)
        if res:
            results.append(res)

    # Final summary
    if len(results) > 1:
        print(f"\n[bold]Summary across biosamples[/bold]")
        tbl = Table()
        for c in ["biosample", "n_peaks", "n_pos_bins", "rate (%)"]:
            tbl.add_column(c)
        for r in results:
            rate = 100 * r["n_pos_bins"] / max(1, r["n_total_bins"])
            tbl.add_row(r["name"], str(r["n_peaks_in_chrom"]),
                        str(r["n_pos_bins"]), f"{rate:.2f}%")
        print(tbl)

    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())