#!/usr/bin/env python
"""Figure 1: Pipeline schematic + 3-chromosome triangulation + cross-chrom matrix.

Three panels:
  A — Pipeline schematic (drawn with matplotlib annotations; or use a
      separately-supplied .svg/.png if you'd prefer a polished version)
  B — Within-chromosome cardiac-vs-noncardiac AUROCs (real vs shuffled)
      across chr22, chr11, chr1
  C — 3x3 cross-chromosome generalization heatmap (train on row, test on col)

Reads:
  /mnt/local_data/data/ag_emb_cardiac/{chr22,chr11,chr1}/results/
      {chrom}_classifier_results.json
  /mnt/local_data/data/ag_emb_cardiac/{chr22,chr11,chr1}/results/
      cross_chromosome.json (where present)

Run:
  python figure_1_triangulation.py
Output:
  figures/figure_1_triangulation.{png,svg,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


DATA_ROOT = Path("/mnt/local_data/data/ag_emb_cardiac")
OUT_DIR = DATA_ROOT / "manuscript" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHROMS = ["chr22", "chr11", "chr1"]
CHROM_LABELS = {"chr22": "chr22", "chr11": "chr11", "chr1": "chr1"}
COLORS = {"real": "#1f77b4", "shuffled": "#888888"}


def load_within_results(chrom: str) -> dict:
    """Load within-chrom classifier results JSON for a chrom."""
    p = DATA_ROOT / chrom / "results" / f"{chrom}_classifier_results.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing")
    return json.loads(p.read_text())


def load_cross_results() -> dict:
    """Load cross-chrom results. Layout in your codebase:

      chr22/results/cross_chromosome_3way.json contains:
        {
          "chroms": ["chr22", "chr11", "chr1"],
          "pair_results": {"chr22_to_chr11": {"real": {...}, "shuffled": {...}, ...}, ...},
          "within_summary": {"chr22": {"real_mean": 0.77, "shuf_mean": 0.48}, ...}
        }

    Falls back to legacy `cross_chromosome.json` (2-way) if 3way missing.
    Returns a flat dict of pair_label -> {real, shuffled} for use by panel C.
    """
    out = {}
    p_3way = DATA_ROOT / "chr22" / "results" / "cross_chromosome_3way.json"
    p_legacy = DATA_ROOT / "chr22" / "results" / "cross_chromosome.json"
    for p in [p_3way, p_legacy]:
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        # 3-way style
        if "pair_results" in d:
            out.update(d["pair_results"])
        else:
            # Legacy: top-level is the dict of pair_label -> info
            for k, v in d.items():
                if isinstance(v, dict) and "real" in v:
                    out[k] = v
        if out:
            break
    return out


def panel_a_schematic(ax) -> None:
    # Balanced vertical and horizontal limits
    ax.set_xlim(-0.2, 14.2)
    ax.set_ylim(0.0, 7.5) 
    ax.axis("off")

    # Boxes: (x, y, w, h, text). 
    # Box 1 & 2 are now perfectly centered vertically between the upper and lower branches.
    boxes = [
        (0.0, 2.9, 2.8, 1.6,
         "DNA sequence\n131 kb window"),
        (3.6, 2.9, 2.8, 1.6,
         "AlphaGenome\nshared trunk"),
        (7.4, 5.2, 3.1, 1.4,
         "AG output heads\n305 DNase tracks"),
        (7.4, 0.8, 3.1, 1.4,
         "3072-dim shared\nembedding"),
        (11.3, 0.8, 2.7, 1.4,
         "L2 linear probe\n→ tissue label"),
    ]
    for x, y, w, h, txt in boxes:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.1",
            linewidth=1.2,
            edgecolor="#333",
            facecolor="#f0f0f0",
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt,
                ha="center", va="center", fontsize=9)

    # Arrows — Adjusted to point exactly to the vertical centers of the target boxes
    arrows = [
        ((2.8, 3.7), (3.6, 3.7)),       # DNA → trunk (horizontal center)
        ((6.4, 4.1), (7.4, 5.9)),       # trunk → heads (points to vertical center of Box 3)
        ((6.4, 3.3), (7.4, 1.5)),       # trunk → embedding (points to vertical center of Box 4)
        ((10.5, 1.5), (11.3, 1.5)),     # embedding → probe (horizontal center)
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="->", mutation_scale=15,
            color="#333", linewidth=1.2))

    # Path labels perfectly centered over their respective zones
    ax.text(8.95, 6.8, "Comparison only",
            fontsize=8, color="#888", ha="center", style="italic")
    ax.text(10.7, 0.3, "Probing pipeline (this study)",
            fontsize=8, color="#888", ha="center", style="italic")
    ax.set_title("A — Linear probing of AG embeddings", loc="left",
                 fontsize=11, fontweight="bold")


def panel_b_within_chrom(ax) -> None:
    chroms = CHROMS
    real_means, real_stds, shuf_means, shuf_stds = [], [], [], []
    for chrom in chroms:
        r = load_within_results(chrom)
        real_aurocs = r.get("real_aurocs", [])
        shuf_aurocs = r.get("shuffled_aurocs", [])
        real_means.append(np.mean(real_aurocs) if real_aurocs else np.nan)
        real_stds.append(np.std(real_aurocs) if real_aurocs else 0)
        shuf_means.append(np.mean(shuf_aurocs) if shuf_aurocs else np.nan)
        shuf_stds.append(np.std(shuf_aurocs) if shuf_aurocs else 0)

    x = np.arange(len(chroms))
    width = 0.36
    ax.bar(x - width / 2, real_means, width, yerr=real_stds, capsize=3,
           label="Real labels", color=COLORS["real"], edgecolor="#333",
           linewidth=0.5)
    ax.bar(x + width / 2, shuf_means, width, yerr=shuf_stds, capsize=3,
           label="Shuffled labels", color=COLORS["shuffled"], edgecolor="#333",
           linewidth=0.5)
    ax.axhline(0.5, color="#aaa", linewidth=0.5, linestyle="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([CHROM_LABELS[c] for c in chroms])
    ax.set_ylabel("AUROC (cardiac vs noncardiac)")
    ax.set_ylim(0.3, 1.0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("B — Within-chromosome AUROC", loc="left",
                 fontsize=11, fontweight="bold")
    for i, (rm, sm) in enumerate(zip(real_means, shuf_means)):
        ax.text(i, max(rm, sm) + 0.03, f"Δ +{rm - sm:.2f}",
                ha="center", fontsize=8)


def panel_c_cross_chrom(ax) -> None:
    cross = load_cross_results()

    n = len(CHROMS)
    matrix = np.full((n, n), np.nan)
    for i, train in enumerate(CHROMS):
        for j, test in enumerate(CHROMS):
            if train == test:
                # Use within-chrom result on the diagonal
                try:
                    r = load_within_results(train)
                    if r.get("real_aurocs"):
                        matrix[i, j] = float(np.mean(r["real_aurocs"]))
                except FileNotFoundError:
                    pass
            else:
                key = f"{train}_to_{test}"
                if key in cross:
                    matrix[i, j] = float(cross[key]["real"]["auroc"])

    im = ax.imshow(matrix, cmap="viridis", vmin=0.5, vmax=0.95, aspect="equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([CHROM_LABELS[c] for c in CHROMS])
    ax.set_yticklabels([CHROM_LABELS[c] for c in CHROMS])
    ax.set_xlabel("Test chromosome")
    ax.set_ylabel("Train chromosome")
    for i in range(n):
        for j in range(n):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.75 else "black", fontsize=10)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("AUROC")
    ax.set_title("C — Cross-chromosome generalization", loc="left",
                 fontsize=11, fontweight="bold")


def main() -> None:
    fig = plt.figure(figsize=(15, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1, 1], wspace=0.32)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    panel_a_schematic(ax_a)
    panel_b_within_chrom(ax_b)
    panel_c_cross_chrom(ax_c)

    fig.suptitle("Figure 1. Linear probing of AlphaGenome embeddings recovers "
                 "cardiac vs noncardiac chromatin accessibility across "
                 "chromosomes.",
                 fontsize=11, y=1.02)

    for ext in ("png", "svg", "pdf"):
        out = OUT_DIR / f"figure_1_triangulation.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()