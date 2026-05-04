#!/usr/bin/env python
"""Phase E step 1 (multi-biosample): fetch held-out biosample peaks.

Generalized from cardiac-only to arbitrary held-out biosamples per
holdout_biosamples.yaml manifest. By default iterates over all biosamples
in the manifest; pass --biosample <name> to fetch one.

For each biosample, downloads the default narrowPeak BED from ENCODE,
restricts to the chromosome from --config, and saves under
peaks_holdout/<biosample_name>/.

Usage:
  # Fetch all biosamples for a given chromosome
  python phase_e_01_fetch_holdout_peaks.py --config configs/config_chr22.yaml

  # Fetch a single biosample
  python phase_e_01_fetch_holdout_peaks.py --config configs/config_chr22.yaml \\
      --biosample substantia_nigra
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich import print
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from lib.bed_utils import restrict_bed_to_chrom
from lib.config import load_config
from lib.encode_api import fetch_file_to_disk, fetch_pinned_experiment

# Helper: import from sibling phase_e/ dir
sys.path.insert(0, str(Path(__file__).parent / "phase_e"))
from holdout_manifest import iter_biosamples
from lib.encode_api import fetch_pinned_file


def fetch_one_biosample(biosample: dict, chrom: str, assembly: str,
                          out_root: Path) -> dict | None:
    """Fetch peaks for a single biosample, return a metadata dict on success."""
    name = biosample["name"]
    exp_acc = biosample["accession"]
    curie = biosample["curie"]
    file_override = biosample.get("file_accession")  # optional manual pin
    bio_dir = out_root / name
    raw_dir = bio_dir / "raw"
    chrom_dir = bio_dir / "chrom"
    raw_dir.mkdir(parents=True, exist_ok=True)
    chrom_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[bold]── {name} ({curie}, {exp_acc}) ──[/bold]")
    if file_override:
        print(f"[dim]Using manifest file_accession override: {file_override}[/dim]")

    chrom_path = chrom_dir / f"{name}.bed"
    # Skip if already fetched (idempotent)
    if chrom_path.exists():
        existing = chrom_path.stat().st_size
        if existing > 0:
            # count lines
            with chrom_path.open() as f:
                n = sum(1 for _ in f)
            print(f"[dim]Already fetched: {chrom_path} "
                  f"({n} peaks on {chrom}). Skipping.[/dim]")
            return {
                **biosample,
                "chrom": chrom,
                "assembly": assembly,
                "chrom_path": str(chrom_path),
                "n_peaks_in_chrom": int(n),
            }

    if file_override:
        # Manifest pinned a specific file — fetch it directly, bypassing
        # the experiment-level resolution.
        try:
            _, file_meta = fetch_pinned_file(file_override)
            exp_full = {"accession": exp_acc}  # minimal stub
        except Exception as e:
            print(f"[red]Could not fetch file {file_override}: {e}[/red]")
            return None
    else:
        exp_full, file_meta = fetch_pinned_experiment(exp_acc, assembly=assembly)
        if exp_full is None:
            print(f"[red]Could not fetch experiment {exp_acc} from ENCODE.[/red]")
            return None
    if file_meta is None:
        print(f"[red]No narrowPeak BED on {assembly} found for {exp_acc}. "
              f"This experiment's peaks may not be reprocessed to "
              f"{assembly}.[/red]")
        files = exp_full.get("files", [])
        bed_files = [f for f in files if f.get("file_format") == "bed"]
        print(f"[dim]BED files in this experiment ({len(bed_files)}):[/dim]")
        for f in bed_files[:10]:
            print(f"  {f.get('accession')} assembly={f.get('assembly')} "
                  f"output_type={f.get('output_type')} "
                  f"format_type={f.get('file_format_type')} "
                  f"status={f.get('status')}")
        return None

    file_acc = file_meta["accession"]
    print(f"[green]Found peak file: {file_acc} "
          f"({file_meta.get('output_type')}, {file_meta.get('assembly')})[/green]")

    suffix = ".bed.gz" if file_meta.get("href", "").endswith(".gz") else ".bed"
    raw_path = raw_dir / f"{name}_{file_acc}{suffix}"
    print(f"[dim]Downloading to {raw_path}...[/dim]")
    fetch_file_to_disk(file_meta, raw_path)
    sz = raw_path.stat().st_size / 1024
    print(f"[dim]  downloaded {sz:.0f} KB[/dim]")

    n = restrict_bed_to_chrom(raw_path, chrom, chrom_path)
    print(f"[green]{chrom} peaks: {n}[/green]")

    if n < 100:
        print(f"[yellow]Only {n} peaks on {chrom}. Phase E results "
              f"may be noisy.[/yellow]")
    elif n < 1000:
        print(f"[yellow]Modest peak count ({n}). Phase E should still "
              f"work but signal will be weaker than training "
              f"biosamples (which had thousands).[/yellow]")

    return {
        **biosample,
        "file_accession": file_acc,
        "chrom": chrom,
        "assembly": assembly,
        "raw_path": str(raw_path),
        "chrom_path": str(chrom_path),
        "n_peaks_in_chrom": int(n),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--biosample", default=None,
                    help="Specific biosample name from manifest. "
                         "Default: iterate all biosamples in manifest.")
    ap.add_argument("--manifest", default=None,
                    help="Path to holdout_biosamples.yaml. "
                         "Default: project root.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    chrom = cfg["locus"]["chrom"]
    assembly = cfg.get("encode_assembly", "GRCh38")
    out_root = Path(cfg["output_dir"]).resolve() / "peaks_holdout"
    out_root.mkdir(parents=True, exist_ok=True)

    biosamples = iter_biosamples(args.biosample,
                                    Path(args.manifest) if args.manifest
                                    else None)

    print(f"[bold]Phase E step 1 (multi-biosample)[/bold]")
    print(f"[dim]chromosome: {chrom}, assembly: {assembly}[/dim]")
    print(f"[dim]biosamples: {len(biosamples)} from manifest[/dim]")

    metadata_per = {}
    for biosample in biosamples:
        meta = fetch_one_biosample(biosample, chrom, assembly, out_root)
        if meta is not None:
            metadata_per[biosample["name"]] = meta
            # Also write per-biosample metadata.json
            bio_meta_path = out_root / biosample["name"] / "metadata.json"
            bio_meta_path.write_text(json.dumps(meta, indent=2))

    # Aggregate metadata at out_root level for downstream visibility
    agg_path = out_root / "metadata.json"
    aggregate = {
        "chrom": chrom,
        "assembly": assembly,
        "biosamples": metadata_per,
    }
    agg_path.write_text(json.dumps(aggregate, indent=2))
    print(f"\n[dim]Wrote {agg_path}[/dim]")

    # Summary table
    if len(metadata_per) > 1:
        print(f"\n[bold]Summary[/bold]")
        tbl = Table()
        for c in ["biosample", "accession", "curie", "n_peaks_in_chrom"]:
            tbl.add_column(c)
        for name, meta in metadata_per.items():
            tbl.add_row(name, meta.get("accession", ""),
                        meta.get("curie", ""),
                        str(meta.get("n_peaks_in_chrom", "?")))
        print(tbl)

    return 0 if metadata_per else 1


if __name__ == "__main__":
    raise SystemExit(main())