#!/usr/bin/env python
"""Phase B / Q5 — H3K27ac modality test.

Tests whether AG embeddings encode tissue identity as captured by
H3K27ac (active enhancer/promoter mark) peaks, in addition to the DNase-seq
peaks already tested. If both modalities work, embeddings encode broader
regulatory state, not just chromatin accessibility specifically.

Strategy
--------
Reuse the existing DNase chr22/chr11/chr1 embeddings — the embedding is
modality-agnostic. Only labels change.

For each chromosome, we:
  1. Fetch H3K27ac narrowPeak BEDs for the same biosamples used in DNase
  2. Relabel the existing bins using H3K27ac peaks
  3. Run step 4 with task=cardiac_vs_noncardiac on the new labels

Output dirs are separate so DNase results aren't clobbered:
  /mnt/local_data/data/ag_emb_cardiac/chr22_h3k27ac/...
The embedding parquet is symlinked from the DNase chr22 dir so we don't
duplicate 4-22 GB files.

Usage:
  python phase_b_q5_h3k27ac.py
  python phase_b_q5_h3k27ac.py --chroms chr22  # just chr22
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from rich import print
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from lib.config import load_config


DNASE_CONFIGS = {
    "chr22": "configs/config_chr22.yaml",
    "chr11": "configs/config_chr11.yaml",
    "chr1": "configs/config_chr1.yaml",
}


def make_h3k27ac_config(dnase_config_path: Path, here: Path) -> Path:
    """Create a sister config for the same chromosome but H3K27ac assay.

    The H3K27ac config:
      - Inherits from _base.yaml as usual
      - Overrides encode_assay to 'Histone ChIP-seq' (ENCODE category for H3K27ac)
      - Adds target_label override for ChIP-seq filtering
      - Points output_dir to a sister dir (e.g. chr22_h3k27ac)
      - References the DNase embedding via embedding_input_dir
    """
    dnase_cfg = load_config(dnase_config_path)
    chrom = dnase_cfg["locus"]["chrom"]
    dnase_out = Path(dnase_cfg["output_dir"]).resolve()

    h3k27ac_out = dnase_out.parent / f"{chrom}_h3k27ac"
    h3k27ac_config_path = here / "configs" / f"config_{chrom}_h3k27ac.yaml"

    cfg_dict = {
        "extends": "_base.yaml",
        "output_dir": str(h3k27ac_out),
        "embedding_input_dir": str(dnase_out),
        "locus": {"chrom": chrom, "start": 1, "end": None},
        "encode_assay": "Histone ChIP-seq",
        "encode_target_label": "H3K27ac",
        "task": "cardiac_vs_noncardiac",
    }
    h3k27ac_config_path.write_text(
        "# Auto-generated H3K27ac config (Phase B / Q5).\n"
        "# Reuses the DNase embedding; relabels with H3K27ac peaks.\n\n"
        + yaml.safe_dump(cfg_dict, sort_keys=False)
    )
    return h3k27ac_config_path


def link_embedding(dnase_out: Path, h3k27ac_out: Path, chrom: str) -> None:
    """Symlink the existing embedding parquet so step 3+4 can find it
    without copying GBs."""
    src = dnase_out / "embedding" / f"{chrom}_128bp_emb.parquet"
    dst_dir = h3k27ac_out / "embedding"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{chrom}_128bp_emb.parquet"
    if dst.is_symlink() or dst.exists():
        return
    dst.symlink_to(src)
    print(f"[dim]  symlinked {dst} -> {src}[/dim]")


def run_step(script: str, config: Path) -> bool:
    """Run one of the pipeline scripts. Returns True on success."""
    cmd = [sys.executable, script, "--config", str(config)]
    print(f"[dim]$ {' '.join(cmd)}[/dim]")
    proc = subprocess.run(cmd, capture_output=False)
    return proc.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=list(DNASE_CONFIGS.keys()))
    ap.add_argument("--summary-out", default=None)
    args = ap.parse_args()

    here = Path(__file__).parent
    h3k27ac_configs = []

    print(f"[bold]Phase B / Q5: H3K27ac modality test[/bold]\n")

    # Step 1: build H3K27ac configs and symlink embeddings
    for chrom in args.chroms:
        if chrom not in DNASE_CONFIGS:
            print(f"[red]No DNase config for {chrom}[/red]")
            return 2
        dnase_path = (here / DNASE_CONFIGS[chrom]).resolve()
        if not dnase_path.exists():
            print(f"[red]DNase config missing: {dnase_path}[/red]")
            return 2
        h3k27ac_path = make_h3k27ac_config(dnase_path, here)
        h3k27ac_configs.append(h3k27ac_path)

        h3k27ac_cfg = load_config(h3k27ac_path)
        link_embedding(Path(h3k27ac_cfg["embedding_input_dir"]).resolve(),
                        Path(h3k27ac_cfg["output_dir"]).resolve(), chrom)

    # Step 2: fetch H3K27ac peaks
    # NOTE: the existing 01_fetch_encode_peaks.py uses cfg["encode_assay"]
    # (DNase-seq), so we just need that script to honor the new assay.
    # Verify this is the case by inspecting the script's logic.
    print("\n[bold]Fetching H3K27ac peaks...[/bold]")
    for cfg_path in h3k27ac_configs:
        if not run_step("01_fetch_encode_peaks.py", cfg_path):
            print(f"[red]Step 1 failed for {cfg_path}[/red]")
            return 1

    # Step 3: relabel bins
    print("\n[bold]Relabeling bins with H3K27ac peaks...[/bold]")
    for cfg_path in h3k27ac_configs:
        if not run_step("03_label_bins.py", cfg_path):
            print(f"[red]Step 3 failed for {cfg_path}[/red]")
            return 1

    # Step 4: classify
    print("\n[bold]Running classifier on H3K27ac labels...[/bold]")
    for cfg_path in h3k27ac_configs:
        if not run_step("04_train_classifier.py", cfg_path):
            print(f"[red]Step 4 failed for {cfg_path}[/red]")
            return 1

    # ---- Aggregate results vs DNase ----
    print("\n[bold]Comparison: H3K27ac vs DNase[/bold]\n")
    tbl = Table(title="cardiac_vs_noncardiac AUROC by modality")
    tbl.add_column("chrom")
    tbl.add_column("DNase real")
    tbl.add_column("DNase shuffled")
    tbl.add_column("DNase Δ")
    tbl.add_column("H3K27ac real")
    tbl.add_column("H3K27ac shuffled")
    tbl.add_column("H3K27ac Δ")

    rows = []
    for chrom in args.chroms:
        dnase_cfg = load_config((here / DNASE_CONFIGS[chrom]).resolve())
        h3_cfg = load_config((here / "configs" / f"config_{chrom}_h3k27ac.yaml"))

        dnase_results_path = (Path(dnase_cfg["output_dir"]) / "results"
                               / f"{chrom}_classifier_results.json")
        h3_results_path = (Path(h3_cfg["output_dir"]) / "results"
                            / f"{chrom}_classifier_results.json")

        if not dnase_results_path.exists() or not h3_results_path.exists():
            tbl.add_row(chrom, *(["missing"] * 6))
            continue

        dnase = json.loads(dnase_results_path.read_text())
        h3 = json.loads(h3_results_path.read_text())

        import numpy as np
        d_real = float(np.mean(dnase["real_aurocs"])) if dnase.get("real_aurocs") else float("nan")
        d_shuf = float(np.mean(dnase["shuffled_aurocs"])) if dnase.get("shuffled_aurocs") else float("nan")
        h_real = float(np.mean(h3["real_aurocs"])) if h3.get("real_aurocs") else float("nan")
        h_shuf = float(np.mean(h3["shuffled_aurocs"])) if h3.get("shuffled_aurocs") else float("nan")

        tbl.add_row(chrom,
                    f"{d_real:.3f}", f"{d_shuf:.3f}", f"{d_real - d_shuf:+.3f}",
                    f"{h_real:.3f}", f"{h_shuf:.3f}", f"{h_real - h_shuf:+.3f}")
        rows.append({"chrom": chrom,
                      "dnase": {"real": d_real, "shuf": d_shuf,
                                 "delta": d_real - d_shuf},
                      "h3k27ac": {"real": h_real, "shuf": h_shuf,
                                    "delta": h_real - h_shuf}})

    print(tbl)

    # Verdict
    if rows:
        import numpy as np
        h3_deltas = [r["h3k27ac"]["delta"] for r in rows]
        d_deltas = [r["dnase"]["delta"] for r in rows]
        print("\n[bold]Verdict:[/bold]")
        if np.mean(h3_deltas) > 0.20:
            print(f"[green]H3K27ac modality also works (mean Δ "
                  f"{np.mean(h3_deltas):.3f}). AG embeddings encode "
                  f"regulatory state broadly, not just chromatin "
                  f"accessibility.[/green]")
        elif np.mean(h3_deltas) > 0.05:
            print(f"[yellow]H3K27ac partial signal (Δ "
                  f"{np.mean(h3_deltas):.3f}, weaker than DNase "
                  f"{np.mean(d_deltas):.3f}).[/yellow]")
        else:
            print(f"[red]H3K27ac null. The embedding's tissue signal is "
                  f"specific to chromatin-accessibility, not generic.[/red]")

    out_path = (Path(args.summary_out) if args.summary_out
                else Path(load_config((here / DNASE_CONFIGS[args.chroms[0]]).resolve())
                            ["output_dir"]).resolve()
                     / "results" / "phase_b_q5_h3k27ac.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"\n[green]Wrote {out_path}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
