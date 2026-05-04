#!/usr/bin/env python
"""Figure 3: Embedding vs AG output heads (Phase D) across chromosomes.

Two panels:
  A — Per-chrom comparison: embedding probe, single-best-head (kidney),
      9-track combo, fair tissue-only (95-track), full 384-track.
      Grouped bars per chrom.
  B — Per-biosample single-track AUROCs on chr22 and chr11 (descriptive
      Baseline A): heart_LV, heart_RV, etc., showing kidney as best
      single discriminator.

Reads:
  /mnt/local_data/data/ag_emb_cardiac/{chr}/results/{chr}_phase_d_heads_comparison.json

Run:
  python figure_3_heads_comparison.py
Output:
  figures/figure_3_heads_comparison.{png,svg,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DATA_ROOT = Path("/mnt/local_data/data/ag_emb_cardiac")
OUT_DIR = DATA_ROOT / "manuscript" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHROMS = ["chr22", "chr11", "chr1"]
APPROACHES = [
    ("embedding", "Embedding\nprobe (3072d)", "#1f77b4"),
    ("9track", "AG 9-track\ncombo", "#ff7f0e"),
    ("tissue", "AG tissue-only\n(95 tracks)", "#2ca02c"),
    ("full", "AG full DNase\n(384 tracks)", "#d62728"),
]
BIOSAMPLES = [
    "heart_left_ventricle", "heart_right_ventricle",
    "heart_right_atrium", "heart_left_atrium",
    "liver", "brain", "kidney", "skeletal_muscle", "lung",
]


def load_phase_d(chrom: str) -> dict | None:
    p = DATA_ROOT / chrom / "results" / f"{chrom}_phase_d_heads_comparison.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def panel_a_comparison(ax) -> None:
    n_app = len(APPROACHES)
    n_chr = len(CHROMS)
    width = 0.18
    x = np.arange(n_chr)

    bars_data = {a: [] for a, _, _ in APPROACHES}

    for chrom in CHROMS:
        d = load_phase_d(chrom)
        if d is None:
            for a, _, _ in APPROACHES:
                bars_data[a].append(np.nan)
            continue
        cmp_dict = d.get("comparison", {})
        bars_data["embedding"].append(cmp_dict.get("embedding_real_mean", np.nan))
        bars_data["9track"].append(cmp_dict.get("combo_real_mean", np.nan))
        bars_data["tissue"].append(cmp_dict.get("fair_tissue_real_mean", np.nan))
        bars_data["full"].append(cmp_dict.get("full_track_real_mean", np.nan))

    for i, (key, label, color) in enumerate(APPROACHES):
        offset = (i - (n_app - 1) / 2) * width
        ax.bar(x + offset, bars_data[key], width, label=label,
               color=color, edgecolor="#333", linewidth=0.5)

    ax.axhline(0.5, color="#aaa", linewidth=0.5, linestyle="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(CHROMS)
    ax.set_ylabel("AUROC (cardiac vs noncardiac)")
    ax.set_ylim(0.5, 1.0)
    
    # FIX: Added a semi-transparent frame and adjusted column spacing to prevent text overlap
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", 
              loc="lower right", ncol=2, fontsize=7.5, columnspacing=0.8)
    
    ax.set_title("A — Embedding vs AG output heads",
                 loc="left", fontsize=11, fontweight="bold")

    for j, chrom in enumerate(CHROMS):
        emb = bars_data["embedding"][j]
        best_ag = max(bars_data["full"][j], bars_data["tissue"][j],
                       bars_data["9track"][j])
        if not np.isnan(emb) and not np.isnan(best_ag):
            tallest = max(emb, best_ag)
            ax.text(j, min(0.98, tallest + 0.03),
                    f"Δ {best_ag - emb:+.02f}",
                    ha="center", fontsize=8, color="#555")


def panel_b_per_biosample(ax) -> None:
    chrom_data = {}
    for chrom in CHROMS:
        d = load_phase_d(chrom)
        if d is None:
            continue
        a = d.get("baseline_a_descriptive", {})
        chrom_data[chrom] = {bio: a.get(bio, {}).get("auroc", np.nan)
                              for bio in BIOSAMPLES}

    if not chrom_data:
        ax.text(0.5, 0.5, "No Phase D data found",
                ha="center", transform=ax.transAxes)
        return

    chroms_present = list(chrom_data.keys())
    x = np.arange(len(BIOSAMPLES))
    
    # FIX: Reduced bar width so 3 adjacent bars fit inside the 1.0 spacing gap
    width = 0.25 

    for i, chrom in enumerate(chroms_present):
        vals = [chrom_data[chrom][b] for b in BIOSAMPLES]
        offset = (i - (len(chroms_present) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=chrom,
               edgecolor="#333", linewidth=0.5)

    # FIX: Use axvspan to create a clean, continuous shaded block covering all cardiac samples
    ax.axvspan(-0.5, 3.5, color="#fee", zorder=0, alpha=0.5)
    
    ax.axhline(0.5, color="#aaa", linewidth=0.5, linestyle="--", zorder=0)
    ax.set_xticks(x)
    
    # FIX: Rotate labels 40 degrees and align right so they don't crash into each other
    ax.set_xticklabels([b.replace("_", " ") for b in BIOSAMPLES], 
                       rotation=40, ha="right", fontsize=8)
                       
    ax.set_ylabel("AUROC vs cardiac_consistent label")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="upper right")
    ax.set_title("B — Single-track AG-head AUROCs (Baseline A)",
                 loc="left", fontsize=11, fontweight="bold")
    ax.text(0.02, 0.98, "Highlighted: cardiac biosamples",
            transform=ax.transAxes, fontsize=8, color="#a55", va="top")
            
            


def main() -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.5),
                                       gridspec_kw={"width_ratios": [1, 1.3]})
    fig.subplots_adjust(wspace=0.32)
    panel_a_comparison(ax_a)
    panel_b_per_biosample(ax_b)

    fig.suptitle("Figure 3. AG embedding linear probe is competitive with "
                 "AG's tissue-specific output heads.",
                 fontsize=11, y=1.02)

    for ext in ("png", "svg", "pdf"):
        out = OUT_DIR / f"figure_3_heads_comparison.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()