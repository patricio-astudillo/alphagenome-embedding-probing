#!/usr/bin/env python
"""Figure 2: Specificity (Phase B Q1) + modality generalization (Phase B Q5).

Two panels:
  A — Per-tissue × per-chrom AUROC heatmap. 5 noncardiac tissues
      (brain, liver, kidney, skeletal_muscle, lung) × 3 chroms,
      tissue-vs-other classification.
  B — DNase vs H3K27ac comparison. Same cardiac-vs-noncardiac task
      with each modality, paired bars per chrom.

Reads:
  Phase B Q1: chr{N}/results/{tissue}_vs_other.json (per-tissue per-chrom)
              or aggregated phase_b_q1_results.json
  Phase B Q5: chr{N}_h3k27ac/results/chr{N}_classifier_results.json

Run:
  python figure_2_specificity_modality.py
Output:
  figures/figure_2_specificity_modality.{png,svg,pdf}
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
TISSUES = ["brain", "liver", "kidney", "skeletal_muscle", "lung"]


def load_q1_aurocs() -> np.ndarray:
    """Load Phase B Q1 per-tissue per-chrom AUROC matrix.

    Per your data layout:
      /mnt/local_data/data/ag_emb_cardiac/{chrom}/results/
          {chrom}_{tissue}_vs_other.json
    Aggregator (chr22/results/phase_b_q1_specificity.json) is preferred
    if it has the right structure; otherwise fall back to per-tissue files.
    """
    matrix = np.full((len(TISSUES), len(CHROMS)), np.nan)

    # Try aggregator first
    agg_path = DATA_ROOT / "chr22" / "results" / "phase_b_q1_specificity.json"
    if agg_path.exists():
        agg = json.loads(agg_path.read_text())
        # Common possible shapes: {tissue: {chrom: {real_mean, ...}}}
        # or {results: [{tissue, chrom, real_aurocs}, ...]}
        # We try the dict-of-dict-of-dict shape first
        for i, tissue in enumerate(TISSUES):
            for j, chrom in enumerate(CHROMS):
                v = (agg.get(tissue, {}).get(chrom, {})
                     if isinstance(agg.get(tissue, {}), dict) else {})
                if isinstance(v, dict):
                    real_aurocs = v.get("real_aurocs")
                    if real_aurocs:
                        matrix[i, j] = float(np.mean(real_aurocs))

    # Fall back to per-tissue files for any cells still NaN
    for i, tissue in enumerate(TISSUES):
        for j, chrom in enumerate(CHROMS):
            if not np.isnan(matrix[i, j]):
                continue
            p = DATA_ROOT / chrom / "results" / f"{chrom}_{tissue}_vs_other.json"
            if p.exists():
                d = json.loads(p.read_text())
                real_aurocs = d.get("real_aurocs", [])
                if real_aurocs:
                    matrix[i, j] = float(np.mean(real_aurocs))
    return matrix


def load_modality_aurocs() -> dict[str, dict[str, float]]:
    """Load DNase and H3K27ac AUROCs per chrom for cardiac vs noncardiac task.

    Sources:
      DNase:    {chrom}/results/{chrom}_classifier_results.json (real_aurocs / shuffled_aurocs)
      H3K27ac:  {chrom}_h3k27ac/results/{chrom}_classifier_results.json
              + chr22/results/phase_b_q5_h3k27ac.json (aggregator, if present)
    """
    # First try the aggregator
    h3_agg_path = DATA_ROOT / "chr22" / "results" / "phase_b_q5_h3k27ac.json"
    h3_agg = None
    if h3_agg_path.exists():
        h3_agg = json.loads(h3_agg_path.read_text())

    out = {}
    for chrom in CHROMS:
        dnase_path = DATA_ROOT / chrom / "results" / f"{chrom}_classifier_results.json"
        h3_path = DATA_ROOT / f"{chrom}_h3k27ac" / "results" / f"{chrom}_classifier_results.json"
        entry = {"dnase_real": np.nan, "dnase_shuf": np.nan,
                 "h3k27ac_real": np.nan, "h3k27ac_shuf": np.nan}
        if dnase_path.exists():
            d = json.loads(dnase_path.read_text())
            if d.get("real_aurocs"):
                entry["dnase_real"] = float(np.mean(d["real_aurocs"]))
            if d.get("shuffled_aurocs"):
                entry["dnase_shuf"] = float(np.mean(d["shuffled_aurocs"]))
        # H3K27ac: prefer aggregator if it has this chrom's numbers, else fallback
        h3_filled = False
        if h3_agg and isinstance(h3_agg, dict):
            # Try common shapes
            chrom_entry = h3_agg.get(chrom) or h3_agg.get(f"{chrom}_h3k27ac")
            if isinstance(chrom_entry, dict):
                ra = chrom_entry.get("real_aurocs", chrom_entry.get("real_mean"))
                sa = chrom_entry.get("shuffled_aurocs", chrom_entry.get("shuf_mean"))
                if isinstance(ra, list) and ra:
                    entry["h3k27ac_real"] = float(np.mean(ra))
                    h3_filled = True
                elif isinstance(ra, (int, float)):
                    entry["h3k27ac_real"] = float(ra)
                    h3_filled = True
                if isinstance(sa, list) and sa:
                    entry["h3k27ac_shuf"] = float(np.mean(sa))
                elif isinstance(sa, (int, float)):
                    entry["h3k27ac_shuf"] = float(sa)
        if not h3_filled and h3_path.exists():
            d = json.loads(h3_path.read_text())
            if d.get("real_aurocs"):
                entry["h3k27ac_real"] = float(np.mean(d["real_aurocs"]))
            if d.get("shuffled_aurocs"):
                entry["h3k27ac_shuf"] = float(np.mean(d["shuffled_aurocs"]))
        out[chrom] = entry
    return out


def panel_a_specificity(ax) -> None:
    matrix = load_q1_aurocs()
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.5, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(CHROMS)))
    ax.set_xticklabels(CHROMS)
    ax.set_yticks(range(len(TISSUES)))
    ax.set_yticklabels([t.replace("_", " ") for t in TISSUES])
    ax.set_xlabel("Chromosome")
    ax.set_title("A — Tissue specificity (tissue vs other)",
                 loc="left", fontsize=11, fontweight="bold")
    for i in range(len(TISSUES)):
        for j in range(len(CHROMS)):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="black", fontsize=10)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("AUROC")


def panel_b_modality(ax) -> None:
    data = load_modality_aurocs()
    chroms = CHROMS
    x = np.arange(len(chroms))
    width = 0.35
    dnase = [data[c]["dnase_real"] for c in chroms]
    h3 = [data[c]["h3k27ac_real"] for c in chroms]
    dnase_shuf = [data[c]["dnase_shuf"] for c in chroms]
    h3_shuf = [data[c]["h3k27ac_shuf"] for c in chroms]

    ax.bar(x - width / 2, dnase, width, label="DNase",
           color="#1f77b4", edgecolor="#333", linewidth=0.5)
    ax.bar(x + width / 2, h3, width, label="H3K27ac",
           color="#d62728", edgecolor="#333", linewidth=0.5)

    # Shuffled overlay (small unfilled bars at expected position)
    ax.scatter(x - width / 2, dnase_shuf, marker="_", s=80, color="#888",
               label="Shuffled", zorder=3)
    ax.scatter(x + width / 2, h3_shuf, marker="_", s=80, color="#888",
               zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(chroms)
    ax.set_ylabel("AUROC (cardiac vs noncardiac)")
    ax.set_ylim(0.3, 1.0)
    ax.axhline(0.5, color="#aaa", linewidth=0.5, linestyle="--", zorder=0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("B — Modality generalization (DNase vs H3K27ac)",
                 loc="left", fontsize=11, fontweight="bold")


def main() -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2),
                                       gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(wspace=0.35)
    panel_a_specificity(ax_a)
    panel_b_modality(ax_b)

    fig.suptitle("Figure 2. Tissue identity in AG embeddings is broad across "
                 "organ systems and modality-general.",
                 fontsize=11, y=1.02)

    for ext in ("png", "svg", "pdf"):
        out = OUT_DIR / f"figure_2_specificity_modality.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
