#!/usr/bin/env python
"""One-time helper: extract AG track metadata via DeepMind's API.

This is needed to map our biosample names (e.g. "heart_left_ventricle")
to the integer track indices that AG's predict() head outputs use.

The alphagenome_pytorch port doesn't bundle the metadata catalog (the
`scripts/extract_track_metadata.py` they reference would need to be run
during package install but isn't run by default). So we get the metadata
directly from DeepMind's API and dump it to a JSON our pipeline can read
without needing any DeepMind API access at runtime.

Setup:
  1. Get a free AlphaGenome API key:
     https://deepmind.google.com/science/alphagenome/  (Sign up)
  2. pip install alphagenome
  3. Set it: export ALPHAGENOME_API_KEY=...
  4. Run this script once. It writes track_metadata_dnase.json
     (and one JSON per output type) under the configured directory.

The metadata files are reused by phase_d_01_extract_predict.py and
phase_d_02_compare_heads.py.

Usage:
  python phase_d_00_extract_track_metadata.py \\
      --output-dir /mnt/local_data/data/ag_emb_cardiac/track_metadata
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rich import print
from rich.table import Table


# All output types that have metadata DataFrames in the DeepMind API.
# We dump everything; phase_d only uses dnase but we may want others later
# (e.g. for the H3K27ac modality test we already did, the chip_histone
# tracks include H3K27ac).
OUTPUT_TYPES = ["DNASE", "ATAC", "RNA_SEQ", "CAGE", "CHIP_HISTONE",
                 "CHIP_TF", "PROCAP", "SPLICE_SITES",
                 "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True,
                    help="Directory to write per-output-type metadata JSONs")
    ap.add_argument("--api-key-env", default="ALPHAGENOME_API_KEY",
                    help="Env var with API key (default: ALPHAGENOME_API_KEY)")
    args = ap.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print(f"[red]Set {args.api_key_env} environment variable to your "
              f"AlphaGenome API key.[/red]")
        print(f"[dim]  Get one (free) at "
              f"https://deepmind.google.com/science/alphagenome/[/dim]")
        return 2

    try:
        from alphagenome.models import dna_client
    except ImportError:
        print("[red]alphagenome SDK not installed. Run: "
              "pip install alphagenome[/red]")
        return 2

    print("[dim]Connecting to AG API...[/dim]")
    model = dna_client.create(api_key)
    metadata_obj = model.output_metadata(organism=dna_client.Organism.HOMO_SAPIENS)

    summary_rows = []
    for ot in OUTPUT_TYPES:
        attr = ot.lower()
        df = getattr(metadata_obj, attr, None)
        if df is None:
            print(f"[yellow]No metadata for {ot}; skipping[/yellow]")
            continue
        records = df.reset_index().rename(columns={"index": "track_index"}
                                           ).to_dict(orient="records")
        out_path = out_dir / f"track_metadata_{attr}.json"
        out_path.write_text(json.dumps(records, indent=2, default=str))
        summary_rows.append({"output_type": ot, "n_tracks": len(records),
                              "path": str(out_path)})

    tbl = Table(title="Track metadata extracted")
    for c in ["output_type", "n_tracks", "path"]:
        tbl.add_column(c)
    for r in summary_rows:
        tbl.add_row(r["output_type"], str(r["n_tracks"]), r["path"])
    print(tbl)

    # Special peek: how many DNase tracks match our biosample CURIEs?
    biosample_curies = {
        "heart_left_ventricle":  "UBERON:0006566",
        "heart_right_ventricle": "UBERON:0006631",
        "heart_right_atrium":    "UBERON:0002079",
        "heart_left_atrium":     "UBERON:0002084",
        "liver":                 "UBERON:0002107",
        "brain":                 "UBERON:0000955",
        "kidney":                "UBERON:0002113",
        "skeletal_muscle":       "UBERON:0001774",
        "lung":                  "UBERON:0002048",
    }
    dnase_path = out_dir / "track_metadata_dnase.json"
    if dnase_path.exists():
        dnase_records = json.loads(dnase_path.read_text())
        print(f"\n[bold]DNase tracks matching our 9 biosamples:[/bold]")
        match_tbl = Table()
        match_tbl.add_column("biosample")
        match_tbl.add_column("UBERON")
        match_tbl.add_column("# matches")
        match_tbl.add_column("biosample_names found")
        for name, curie in biosample_curies.items():
            matches = [r for r in dnase_records
                        if r.get("ontology_curie") == curie]
            match_tbl.add_row(name, curie, str(len(matches)),
                                ", ".join({r.get("biosample_name", "?")
                                            for r in matches})[:80])
        print(match_tbl)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())