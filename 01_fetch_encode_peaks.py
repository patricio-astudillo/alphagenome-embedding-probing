#!/usr/bin/env python
"""Step 1: Fetch narrowPeak BEDs for all biosamples, restrict to the
configured chromosome.

Generalized to support multiple assays:
  - DNase-seq (default, no target needed)
  - Histone ChIP-seq (requires `encode_target_label`, e.g. "H3K27ac")
  - TF ChIP-seq (requires `encode_target_label`, e.g. "CTCF")

Iterates ENCODE search results (most recent first) until it finds an
experiment with a usable narrowPeak file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich import print
from rich.table import Table

from lib.bed_utils import restrict_bed_to_chrom
from lib.config import load_config
from lib.encode_api import (
    EXPLICIT_ACCESSIONS, fetch_file_to_disk, fetch_pinned_experiment,
    fetch_pinned_file, find_experiment_with_peaks,
)


def process_biosample(name: str, biosample_term_name: str, chrom: str,
                       assay: str, assembly: str, out_dir: Path,
                       target_label: str = None) -> dict:
    print(f"\n[bold]{name}[/bold]  ({biosample_term_name})")

    if name in EXPLICIT_ACCESSIONS:
        pin = EXPLICIT_ACCESSIONS[name]
        if "file_accession" in pin:
            exp_acc, file_meta = fetch_pinned_file(pin["file_accession"])
        elif "experiment_accession" in pin:
            exp_acc = pin["experiment_accession"]
            _, file_meta = fetch_pinned_experiment(exp_acc, assembly=assembly)
            if file_meta is None:
                print(f"[red]  pinned experiment {exp_acc}: no narrowPeak BED "
                      f"on {assembly}[/red]")
                return {"name": name, "status": "no_narrowpeak",
                        "experiment": exp_acc}
        else:
            print(f"[red]  EXPLICIT_ACCESSIONS[{name}] has neither "
                  f"file_accession nor experiment_accession[/red]")
            return {"name": name, "status": "bad_pin"}
    else:
        exp_full, file_meta = find_experiment_with_peaks(
            biosample_term_name, assay, assembly,
            target_label=target_label)
        if exp_full is None or file_meta is None:
            target_str = f" (target={target_label})" if target_label else ""
            print(f"[red]  no released {assay}{target_str} experiment with "
                  f"narrowPeak found for '{biosample_term_name}' on "
                  f"{assembly}[/red]")
            return {"name": name, "status": "not_found"}
        exp_acc = exp_full["accession"]

    file_acc = file_meta["accession"]
    print(f"  experiment: {exp_acc}, file: {file_acc} "
          f"({file_meta.get('output_type')})")

    suffix = ".bed.gz" if file_meta.get("href", "").endswith(".gz") else ".bed"
    raw_path = out_dir / "raw" / f"{name}_{file_acc}{suffix}"
    fetch_file_to_disk(file_meta, raw_path)

    chrom_path = out_dir / "chrom" / f"{name}.bed"
    n = restrict_bed_to_chrom(raw_path, chrom, chrom_path)
    print(f"  peaks on {chrom}: {n}")
    return {"name": name, "experiment": exp_acc, "file": file_acc,
            "peaks_in_chrom": n, "status": "ok"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    chrom = cfg["locus"]["chrom"]
    assay = cfg.get("encode_assay", "DNase-seq")
    assembly = cfg.get("encode_assembly", "GRCh38")
    target_label = cfg.get("encode_target_label")  # e.g. "H3K27ac"
    out_dir = Path(cfg["output_dir"]).resolve() / "peaks"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bold]Chromosome:[/bold] {chrom}  assay: {assay}  "
          f"assembly: {assembly}"
          + (f"  target: {target_label}" if target_label else ""))

    summaries = []
    for bs in cfg["encode"]["cardiac_biosamples"]:
        s = process_biosample(bs["name"], bs["biosample_term_name"], chrom,
                                assay, assembly, out_dir, target_label)
        s["role"] = bs.get("role", "cardiac")
        s["class"] = "cardiac"
        summaries.append(s)
    for bs in cfg["encode"]["noncardiac_biosamples"]:
        s = process_biosample(bs["name"], bs["biosample_term_name"], chrom,
                                assay, assembly, out_dir, target_label)
        s["role"] = "negative"
        s["class"] = "noncardiac"
        summaries.append(s)

    tbl = Table(title="ENCODE peak fetch summary")
    for c in ["name", "class", "role", "experiment", "file",
              "peaks_in_chrom", "status"]:
        tbl.add_column(c)
    for s in summaries:
        tbl.add_row(
            s.get("name", ""), s.get("class", ""), s.get("role", ""),
            s.get("experiment", "-"), s.get("file", "-"),
            str(s.get("peaks_in_chrom", "-")), s.get("status", "-"),
        )
    print()
    print(tbl)

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"\n[green]Wrote {out_dir / 'summary.json'}[/green]")

    n_ok = sum(1 for s in summaries if s.get("status") == "ok")
    n_cardiac_ok = sum(1 for s in summaries if s.get("status") == "ok"
                        and s.get("class") == "cardiac")
    print(f"[dim]{n_ok} biosamples successful "
          f"({n_cardiac_ok} cardiac, {n_ok - n_cardiac_ok} noncardiac)[/dim]")
    if n_cardiac_ok < 2:
        print("[red]Fewer than 2 cardiac biosamples — can't do "
              "train-on-N/heldout-on-M evaluation. Investigate.[/red]")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
