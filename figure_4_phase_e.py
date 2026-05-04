#!/usr/bin/env python
"""Figure 4: Held-out biosample generalization (Phase E, multi-biosample).

Multi-biosample version. Three heatmap panels, each rows=biosamples,
cols=chroms, with AUROC values in cells:

  A — E.2 representation transfer: embedding probe AUROC. The headline.
  B — E.2 supervision-bound: (embedding probe AUROC − AG tissue-only AUROC).
      Diverging colormap on 0. Where >= 0, the embedding matches/exceeds
      the strongest AG baseline. Pattern grows positive with chrom size.
  C — E.1 classifier transfer: chr-cardiac classifier applied to held-out
      biosample peaks. Shows partial cross-tissue signal in substantia
      nigra; cardiac myoblast inverse on chr22 (developmental progenitor).

Biosamples (rows): substantia_nigra (tissue), cardiac_myoblast
(iPSC-diff), nci_h510a (cell line). Order chosen to put tissue first
(biological gold standard), then iPSC-diff, then cell line.

Chroms (cols): chr22, chr11, chr1. Order matches all other figures.

Reads from each chrom:
  /mnt/local_data/data/ag_emb_cardiac/{chr}/results/{chr}_{biosample}_phase_e_holdout.json

Run:
  python figure_4_phase_e.py

Output:
  figures/figure_4_phase_e.{png,svg,pdf}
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

# Order: tissue first (gold standard), then iPSC-diff, then cell line.
# This is a biological readability choice, not numeric ordering.
BIOSAMPLES = [
    ("substantia_nigra", "Substantia nigra\n(tissue)"),
    ("cardiac_myoblast", "Cardiac myoblast\n(iPSC-diff)"),
    ("nci_h510a", "NCI-H510A\n(cell line)"),
]


def load_phase_e(chrom: str, biosample: str) -> dict | None:
    p = (DATA_ROOT / chrom / "results"
         / f"{chrom}_{biosample}_phase_e_holdout.json")
    if not p.exists():
        return None
    return json.loads(p.read_text())


def build_matrix(metric_fn) -> np.ndarray:
    """Build a (n_biosamples, n_chroms) matrix using metric_fn(chrom_data)."""
    M = np.full((len(BIOSAMPLES), len(CHROMS)), np.nan)
    for i, (bio_name, _) in enumerate(BIOSAMPLES):
        for j, chrom in enumerate(CHROMS):
            d = load_phase_e(chrom, bio_name)
            if d is None:
                continue
            M[i, j] = metric_fn(d)
    return M


def panel_heatmap(ax, M, title, vmin, vmax, cmap, fmt="{:.3f}",
                    cbar_label="AUROC", show_yticklabels=True,
                    midpoint=None) -> None:
    """Render one biosample × chrom heatmap with values printed in cells."""
    if midpoint is not None:
        from matplotlib.colors import TwoSlopeNorm
        norm = TwoSlopeNorm(vmin=vmin, vcenter=midpoint, vmax=vmax)
        im = ax.imshow(M, aspect="auto", cmap=cmap, norm=norm)
    else:
        im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                txt = "—"
                color = "#999"
            else:
                txt = fmt.format(v)
                if midpoint is not None:
                    distance = abs(v - midpoint) / max(
                        abs(vmax - midpoint), abs(vmin - midpoint))
                    color = "white" if distance > 0.55 else "#222"
                else:
                    rel = (v - vmin) / max(vmax - vmin, 1e-9)
                    color = "white" if rel > 0.55 else "#222"
            ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                    color=color, fontweight="bold")

    ax.set_xticks(range(len(CHROMS)))
    ax.set_xticklabels(CHROMS)
    if show_yticklabels:
        ax.set_yticks(range(len(BIOSAMPLES)))
        ax.set_yticklabels([label for _, label in BIOSAMPLES],
                            fontsize=9)
    else:
        ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6),
                              gridspec_kw={"width_ratios": [1.05, 1.0, 0.95]})
    fig.subplots_adjust(wspace=0.55, top=0.83, bottom=0.10,
                         left=0.08, right=0.98)

    # ─── Panel A: E.2 embedding probe AUROC ───
    M_emb = build_matrix(
        lambda d: d["e2_representation_transfer"]["embedding"]["real_mean"]
    )
    panel_heatmap(axes[0], M_emb,
                    "A — E.2 embedding probe (3072d)",
                    vmin=0.85, vmax=1.0, cmap="viridis",
                    cbar_label="AUROC")

    # ─── Panel B: E.2 embedding − AG tissue-only ───
    def emb_minus_tissue(d):
        emb = d["e2_representation_transfer"]["embedding"]["real_mean"]
        tiss = d["e2_representation_transfer"]["ag_tissue_only"]
        if tiss is None:
            return np.nan
        return emb - tiss["real_mean"]
    M_diff = build_matrix(emb_minus_tissue)
    abs_max = max(0.06, np.nanmax(np.abs(M_diff)) * 1.05)
    panel_heatmap(axes[1], M_diff,
                    "B — Embedding − AG tissue-only",
                    vmin=-abs_max, vmax=abs_max,
                    cmap="RdBu_r", fmt="{:+.3f}",
                    cbar_label="Δ AUROC", midpoint=0.0,
                    show_yticklabels=False)

    # ─── Panel C: E.1 cardiac classifier transfer ───
    M_e1 = build_matrix(
        lambda d: d["e1_classifier_transfer"]["real_auroc"]
    )
    panel_heatmap(axes[2], M_e1,
                    "C — E.1 cardiac classifier transfer",
                    vmin=0.35, vmax=0.75,
                    cmap="RdBu_r", midpoint=0.5,
                    cbar_label="AUROC",
                    show_yticklabels=False)

    fig.suptitle("Figure 4. AG embeddings encode tissue identity for "
                 "biosamples absent from AG's output catalog, across three "
                 "biosample types.",
                 fontsize=11, y=0.96)

    for ext in ("png", "svg", "pdf"):
        out = OUT_DIR / f"figure_4_phase_e.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()