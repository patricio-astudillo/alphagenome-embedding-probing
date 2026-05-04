#!/usr/bin/env python
"""Phase B / Q1 — specificity test orchestrator.

For each (chromosome, noncardiac tissue) pair, runs the
`<tissue>_vs_other` task by invoking 04_train_classifier.py. Then
aggregates the results into a single comparison table.

This answers the reviewer question: "Does AG embeddings encode tissue
identity broadly, or is it cardiac-specific?"

The expected pattern if embeddings broadly encode tissue:
  - Each <tissue>_vs_other gives real AUROC ~0.7-0.9, shuffled ~0.5
  - Per-tissue AUROCs are similar magnitude across chromosomes
  - Cardiac is not uniquely high

If embeddings are cardiac-specific:
  - Only cardiac_vs_noncardiac gives strong AUROC
  - Other tissues' tests give near-chance AUROC

Output: <chr22 output_dir>/results/phase_b_q1_specificity_summary.json
        plus per-(chrom,tissue) <tissue>_vs_other.json files written by
        the underlying classifier script.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from rich import print
from rich.table import Table

# We import lib for path resolution but call 04_train_classifier.py via
# subprocess so the analysis stays decoupled from internals.
sys.path.insert(0, str(Path(__file__).parent))
from lib.config import load_config
from lib.data_io import results_path


# Default tissues to test specificity for. All noncardiac biosamples in
# the standard config. Cardiac itself is already tested via
# cardiac_vs_noncardiac (the original task).
DEFAULT_TISSUES = ["liver", "brain", "kidney", "skeletal_muscle", "lung"]

DEFAULT_CONFIGS = [
    "configs/config_chr22.yaml",
    "configs/config_chr11.yaml",
    "configs/config_chr1.yaml",
]


def run_one(config_path: Path, task: str, force: bool) -> dict:
    """Run 04_train_classifier.py for one (chrom, task). Skip if results
    already exist unless force=True."""
    cfg = load_config(config_path)
    out_dir = Path(cfg["output_dir"]).resolve()
    chrom = cfg["locus"]["chrom"]

    # Output filename uses the task name as suffix, except
    # cardiac_vs_noncardiac which keeps the legacy "classifier_results" name.
    suffix = ("classifier_results" if task == "cardiac_vs_noncardiac"
              else task)
    out_path = results_path(out_dir, chrom, suffix=suffix)
    if out_path.exists() and not force:
        print(f"[dim]  already done: {out_path.name}[/dim]")
        return json.loads(out_path.read_text())

    print(f"[bold]Running:[/bold] {chrom} × {task}")
    cmd = [sys.executable, "04_train_classifier.py",
           "--config", str(config_path), "--task", task]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[red]Failed: {chrom} × {task}[/red]")
        print(f"[red]stderr:[/red]\n{proc.stderr}")
        return {"chromosome": chrom, "task": task, "status": "failed",
                "stderr": proc.stderr}
    if not out_path.exists():
        print(f"[red]Script ran but didn't produce {out_path}[/red]")
        print(f"[red]stdout last 20 lines:[/red]")
        print("\n".join(proc.stdout.split("\n")[-20:]))
        return {"chromosome": chrom, "task": task, "status": "no_output"}
    return json.loads(out_path.read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                    help="Per-chromosome configs (default: chr22, chr11, chr1)")
    ap.add_argument("--tissues", nargs="+", default=DEFAULT_TISSUES,
                    help=f"Tissues to test (default: {DEFAULT_TISSUES})")
    ap.add_argument("--include-cardiac-baseline", action="store_true",
                    default=True,
                    help="Include cardiac_vs_noncardiac results for context")
    ap.add_argument("--force", action="store_true",
                    help="Re-run even if results exist")
    ap.add_argument("--summary-out", default=None,
                    help="Output JSON path. Default: chr22/results/phase_b_q1_specificity.json")
    args = ap.parse_args()

    # Resolve config paths (script dir relative)
    here = Path(__file__).parent
    config_paths = [(here / c).resolve() if not Path(c).is_absolute() else Path(c)
                    for c in args.configs]
    for p in config_paths:
        if not p.exists():
            print(f"[red]Config missing: {p}[/red]")
            return 2

    # Build list of (config, task) jobs
    jobs = []
    if args.include_cardiac_baseline:
        for cp in config_paths:
            jobs.append((cp, "cardiac_vs_noncardiac"))
    for cp in config_paths:
        for tissue in args.tissues:
            jobs.append((cp, f"{tissue}_vs_other"))

    print(f"[bold]Phase B / Q1: specificity test[/bold]")
    print(f"[dim]Will run {len(jobs)} (chrom × task) combinations[/dim]")

    results = []
    for cp, task in jobs:
        r = run_one(cp, task, force=args.force)
        results.append(r)

    # Build summary table
    print("\n[bold]Summary[/bold]\n")

    # Group by task, columns = chromosomes
    chroms = []
    tasks = []
    for r in results:
        if r.get("chromosome") and r["chromosome"] not in chroms:
            chroms.append(r["chromosome"])
        if r.get("task") and r["task"] not in tasks:
            tasks.append(r["task"])

    tbl = Table(title="Per-tissue specificity AUROCs (real / shuffled / delta)")
    tbl.add_column("task")
    for chrom in chroms:
        tbl.add_column(f"{chrom}\nreal")
        tbl.add_column(f"{chrom}\nshuffled")
        tbl.add_column(f"{chrom}\nΔ")

    rows_for_summary = []
    for task in tasks:
        row = [task]
        deltas = []
        for chrom in chroms:
            match = next((r for r in results
                          if r.get("chromosome") == chrom
                          and r.get("task") == task), None)
            if not match or not match.get("real_aurocs"):
                row += ["-", "-", "-"]
                continue
            real = float(np.mean(match["real_aurocs"]))
            shuf = (float(np.mean(match["shuffled_aurocs"]))
                    if match.get("shuffled_aurocs") else float("nan"))
            delta = real - shuf if not np.isnan(shuf) else float("nan")
            deltas.append(delta)
            row += [f"{real:.3f}", f"{shuf:.3f}",
                     f"{delta:+.3f}" if not np.isnan(delta) else "-"]
        tbl.add_row(*row)
        rows_for_summary.append({
            "task": task,
            "delta_mean_across_chroms": (float(np.mean(deltas))
                                          if deltas else float("nan")),
            "delta_std_across_chroms": (float(np.std(deltas))
                                         if len(deltas) > 1 else float("nan")),
        })

    print(tbl)

    # Verdict
    print("\n[bold]Verdict:[/bold]")
    cardiac_row = next((r for r in rows_for_summary
                        if r["task"] == "cardiac_vs_noncardiac"), None)
    other_rows = [r for r in rows_for_summary
                  if r["task"] != "cardiac_vs_noncardiac"
                  and not np.isnan(r["delta_mean_across_chroms"])]
    if cardiac_row and other_rows:
        cardiac_delta = cardiac_row["delta_mean_across_chroms"]
        other_deltas = [r["delta_mean_across_chroms"] for r in other_rows]
        n_strong = sum(1 for d in other_deltas if d > 0.20)
        n_moderate = sum(1 for d in other_deltas if 0.05 < d <= 0.20)
        n_null = sum(1 for d in other_deltas if d <= 0.05)

        print(f"  Cardiac vs noncardiac delta:        {cardiac_delta:+.3f}")
        print(f"  Other tissues with strong signal (Δ > 0.20): "
              f"{n_strong}/{len(other_rows)}")
        print(f"  Other tissues with moderate signal (0.05 < Δ ≤ 0.20): "
              f"{n_moderate}/{len(other_rows)}")
        print(f"  Other tissues with null signal (Δ ≤ 0.05): "
              f"{n_null}/{len(other_rows)}")

        if n_strong >= len(other_rows) * 0.6:
            print(f"\n[green]BROAD: AG embeddings encode tissue identity for "
                  f"most tested tissues. The cardiac result generalizes — "
                  f"this is a stronger paper claim.[/green]")
        elif n_strong + n_moderate >= len(other_rows) * 0.6:
            print(f"\n[yellow]PARTIAL: Embeddings encode some tissues better "
                  f"than others. Tissue identity is in the embedding but "
                  f"not uniformly across tissues.[/yellow]")
        else:
            print(f"\n[red]CARDIAC-SPECIFIC: Only cardiac shows strong "
                  f"signal. Embedding's tissue information is mostly "
                  f"cardiac, not generic. Narrower paper claim.[/red]")

    # Save summary
    out_path = (Path(args.summary_out) if args.summary_out
                else Path(load_config(config_paths[0])["output_dir"]).resolve()
                     / "results" / "phase_b_q1_specificity.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "tissues": args.tissues,
        "chroms": chroms,
        "per_run_results": results,
        "summary_rows": rows_for_summary,
    }, indent=2))
    print(f"\n[green]Wrote {out_path}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
