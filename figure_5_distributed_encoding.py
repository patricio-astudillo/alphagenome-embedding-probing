#!/usr/bin/env python
"""Figure 5: Distributed-dimension encoding (Phase B Q3).

Run:
  python figure_5_distributed_encoding.py
Output:
  figures/figure_5_distributed_encoding.{png,svg,pdf}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


DATA_ROOT = Path("/mnt/local_data/data/ag_emb_cardiac")
OUT_DIR = DATA_ROOT / "manuscript" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHROMS = ["chr22", "chr11", "chr1"]
N_TOTAL_DIMS = 3072
TOP_K_FOR_RS = 50  

PAIRS = [
    ("chr22", "chr11"),
    ("chr22", "chr1"),
    ("chr11", "chr1"),
]


def load_q3() -> dict | None:
    p = DATA_ROOT / "chr22" / "results" / "phase_b_q3_feature_importance.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _extract_value(item) -> float | None:
    if isinstance(item, (int, float)):
        return float(item)
    if isinstance(item, dict):
        for key in ("jaccard", "jaccard_similarity", "value", "overlap_jaccard"):
            v = item.get(key)
            if isinstance(v, (int, float)):
                return float(v)
        for v in item.values():
            if isinstance(v, (int, float)):
                return float(v)
    return None


def _maybe_count_to_jaccard(value: float, top_k: int = TOP_K_FOR_RS) -> float:
    if value > 1.0:
        return value / (2 * top_k - value)
    return value


def parse_analysis_1(block: dict) -> dict[tuple[str, str], list[tuple[int, float]]]:
    out = defaultdict(list)
    pat = re.compile(r"K\s*=\s*(\d+)\s*/\s*(\S+?)\s*[\u2229∩&,]\s*(\S+)")
    for k, v in block.items():
        m = pat.match(str(k))
        if not m:
            alt = re.match(r"K\s*=\s*(\d+)[\s/_]+(chr\w+)[^\w](chr\w+)", str(k))
            if not alt:
                continue
            m = alt
        K_int = int(m.group(1))
        chrA = m.group(2).strip()
        chrB = m.group(3).strip()
        val = _extract_value(v)
        if val is None:
            continue
        pair = tuple(sorted([chrA, chrB]))
        out[pair].append((K_int, val))
    for pair in out:
        out[pair].sort()
    return dict(out)


def parse_analysis_2(block: dict) -> dict:
    out = {}
    per_chrom_block = block.get("per_chrom") if isinstance(block, dict) else None
    if isinstance(per_chrom_block, dict) and per_chrom_block:
        for chrom, sub in per_chrom_block.items():
            if not isinstance(sub, dict):
                continue
            parsed = _parse_single_chrom_ablation(sub)
            if parsed:
                out[chrom] = parsed
        if out:
            return out

    parsed = _parse_single_chrom_ablation(block)
    if parsed:
        out["chr22"] = parsed
    return out


def _parse_single_chrom_ablation(sub: dict) -> dict | None:
    K_to_inner = {}
    for k, v in sub.items():
        if k == "per_chrom":
            continue 
        try:
            K_int = int(str(k))
        except (ValueError, TypeError):
            continue
        if not isinstance(v, dict):
            continue
        K_to_inner[K_int] = v

    if not K_to_inner:
        return None

    sorted_Ks = sorted(K_to_inner.keys())
    means, stds, deltas = [], [], []
    baseline_mean = None
    for K in sorted_Ks:
        inner = K_to_inner[K]
        m = inner.get("mean")
        s = inner.get("std")
        d_ = inner.get("delta")
        if K == 0:
            baseline_mean = float(m) if isinstance(m, (int, float)) else None
        means.append(float(m) if isinstance(m, (int, float)) else None)
        stds.append(float(s) if isinstance(s, (int, float)) else 0.0)
        deltas.append(float(d_) if isinstance(d_, (int, float)) else None)

    return {
        "Ks": sorted_Ks,
        "means": means,
        "stds": stds,
        "deltas": deltas,
        "baseline_mean": baseline_mean,
    }


def parse_analysis_3(block: dict) -> dict[str, list[float]]:
    out = {}
    for chrom in CHROMS:
        v = block.get(chrom)
        vals = None
        if isinstance(v, list):
            vals = [float(x) for x in v if isinstance(x, (int, float))]
        elif isinstance(v, (int, float)):
            vals = [float(v)]
        elif isinstance(v, dict):
            for key in ("jaccards", "values", "per_fold", "per_fold_jaccard"):
                if key in v and isinstance(v[key], list):
                    vals = [float(x) for x in v[key] if isinstance(x, (int, float))]
                    break
            if vals is None:
                vals = [float(x) for x in v.values() if isinstance(x, (int, float))]
        if vals:
            converted = [_maybe_count_to_jaccard(x) for x in vals]
            out[chrom] = converted
    return out


def panel_a_jaccard(ax) -> None:
    q3 = load_q3()
    if q3 is None:
        return

    block = q3.get("analysis_1_dim_overlap", {})
    pair_curves = parse_analysis_1(block)

    colors = {("chr11", "chr22"): "#1f77b4",
              ("chr1", "chr22"): "#ff7f0e",
              ("chr1", "chr11"): "#2ca02c"}

    all_Ks = set()
    for pair, ks_js in pair_curves.items():
        Ks = [k for k, _ in ks_js]
        Js = [j for _, j in ks_js]
        all_Ks.update(Ks)
        label = f"{pair[0]} ∩ {pair[1]}"
        ax.plot(Ks, Js, marker="o", color=colors.get(pair, "#666"),
                label=label, linewidth=1.5)

    if all_Ks:
        sorted_Ks = sorted(all_Ks)
        ax.plot(sorted_Ks, [k / N_TOTAL_DIMS for k in sorted_Ks],
                marker="x", color="#888", linestyle="--", linewidth=1,
                label="Random (K/N)")

    ax.set_xscale("log")
    ax.set_xlabel("K (top-K dimensions per chrom)")
    ax.set_ylabel("Jaccard similarity")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    
    # FIX: Added a line break (\n) to prevent horizontal collision
    ax.set_title("A — Top-K cross-chrom\ndimension overlap",
                 loc="left", fontsize=11, fontweight="bold")


def panel_b_ablation(ax) -> None:
    q3 = load_q3()
    if q3 is None:
        return

    block = q3.get("analysis_2_ablation", {})
    parsed = parse_analysis_2(block)

    colors = {"chr22": "#1f77b4", "chr11": "#ff7f0e", "chr1": "#2ca02c"}

    for chrom_label in CHROMS:
        if chrom_label not in parsed:
            continue
        data = parsed[chrom_label]
        Ks = data["Ks"]
        deltas = data["deltas"]
        stds = data["stds"]
        
        b_val = data["baseline_mean"]
        lbl = f"{chrom_label} (base: {b_val:.3f})" if b_val is not None else chrom_label

        plot_Ks = [K for K in Ks if K > 0]
        plot_deltas = [d for K, d in zip(Ks, deltas) if K > 0]
        plot_stds = [s for K, s in zip(Ks, stds) if K > 0]

        ax.errorbar(plot_Ks, plot_deltas, yerr=plot_stds,
                    marker="o", color=colors.get(chrom_label, "#666"),
                    capsize=3, linewidth=1.5, label=lbl)

    ax.axhline(0, color="#aaa", linewidth=0.5, linestyle="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("K (top dimensions removed)")
    ax.set_ylabel("Δ AUROC (after drop − baseline)")
    
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="lower left", fontsize=8)
    
    # FIX: Added a line break (\n) to prevent horizontal collision
    ax.set_title("B — Top-K dimension\nablation",
                 loc="left", fontsize=11, fontweight="bold")


def panel_c_real_vs_shuffled(ax) -> None:
    q3 = load_q3()
    if q3 is None:
        return

    block = q3.get("analysis_3_real_vs_shuffled_overlap", {})
    chrom_data = parse_analysis_3(block)

    positions = list(range(1, len(chrom_data) + 1))
    labels = list(chrom_data.keys())

    multi = all(len(v) > 1 for v in chrom_data.values())
    if multi:
        bp = ax.boxplot([chrom_data[c] for c in labels],
                          positions=positions, widths=0.5, patch_artist=True,
                          showmeans=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#dbe7f5")
        max_val = max(max(v) for v in chrom_data.values())
    else:
        vals = [chrom_data[c][0] for c in labels]
        ax.bar(positions, vals, 0.5, color="#dbe7f5",
               edgecolor="#333", linewidth=0.5)
        for p, v in zip(positions, vals):
            ax.text(p, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
        max_val = max(vals)

    rand_J = TOP_K_FOR_RS / N_TOTAL_DIMS 
    ax.axhline(rand_J, color="#a04", linewidth=0.8, linestyle="--",
               label=f"Random Jaccard ({rand_J:.3f})")

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"Jaccard (real top-{TOP_K_FOR_RS} ∩ shuffled)")
    ax.set_ylim(0, max(0.10, max_val * 1.4))
    
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    
    # FIX: Added a line break (\n) to prevent horizontal collision
    ax.set_title("C — Real vs shuffled\ntop-50 overlap",
                 loc="left", fontsize=11, fontweight="bold")
                 
    ax.text(0.5, 0.85, "Near-random overlap →\nreal signal is genuine",
            transform=ax.transAxes, fontsize=8, color="#555", ha="center",
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))


def main() -> None:
    # FIX: Increased width and height significantly to give text breathing room
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14, 5.0))
    
    # FIX: Hardcoded margins to guarantee nothing gets clipped at the top/bottom
    fig.subplots_adjust(top=0.82, bottom=0.15, wspace=0.35)
    
    panel_a_jaccard(ax_a)
    panel_b_ablation(ax_b)
    panel_c_real_vs_shuffled(ax_c)

    # FIX: Anchored the title safely inside the top margin block
    fig.suptitle("Figure 5. Tissue identity is encoded in a distributed, "
                 "redundant fashion across AG embedding dimensions.",
                 fontsize=12, y=0.98, fontweight="bold")

    # FIX: Added pad_inches to ensure a safe white border around the final PDF
    for ext in ("png", "svg", "pdf"):
        out = OUT_DIR / f"figure_5_distributed_encoding.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.1, dpi=200)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()