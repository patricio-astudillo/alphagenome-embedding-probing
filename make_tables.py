#!/usr/bin/env python
"""Generate supplementary tables S1-S6 from result JSONs.

Tables produced:
  S1 — Within-chromosome cardiac vs noncardiac AUROCs (chr22, chr11, chr1)
       with shuffled controls and per-fold values.
  S2 — Cardiac vs skeletal muscle (strict task) AUROCs.
  S3 — H3K27ac vs DNase modality comparison.
  S4 — Phase D heads-vs-embedding comparison across all 4 baselines × 3 chroms.
  S5 — Phase E held-out biosample E.1 + E.2 results across chromosomes
       and biosamples (multi-biosample: cardiac_myoblast, substantia_nigra,
       nci_h510a).
  S6 — Phase B Q1 per-tissue specificity (tissue-vs-other) across
       chromosomes.

Each table is written as both .md (for inclusion in the manuscript) and
.csv (for downstream use).

Run:
  python make_tables.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Sequence


DATA_ROOT = Path("/mnt/local_data/data/ag_emb_cardiac")
OUT_DIR = DATA_ROOT / "manuscript" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHROMS = ["chr22", "chr11", "chr1"]

# Phase E biosamples — order matches Figure 4 (tissue first, iPSC-diff,
# cell line). Names match the lower_snake_case used in filenames.
HOLDOUT_BIOSAMPLES = [
    ("substantia_nigra", "Substantia nigra", "tissue"),
    ("cardiac_myoblast", "Cardiac myoblast", "iPSC-diff"),
    ("nci_h510a",        "NCI-H510A",         "cell line"),
]


def safe_mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else float("nan")


def safe_std(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x is not None]
    return stdev(xs) if len(xs) > 1 else 0.0


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def write_table(rows: list[list[str]], header: list[str], stem: str,
                  caption: str) -> None:
    """Write rows as both markdown table and CSV."""
    md_path = OUT_DIR / f"{stem}.md"
    csv_path = OUT_DIR / f"{stem}.csv"

    md_lines = [f"**{caption}**", ""]
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        md_lines.append("| " + " | ".join(row) + " |")
    md_path.write_text("\n".join(md_lines) + "\n")

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {md_path} and {csv_path}")


def table_s1_within_chrom() -> None:
    header = ["chromosome", "n_bins", "real AUROC mean ± std",
              "shuffled AUROC mean ± std", "Δ vs shuffled",
              "per-fold real AUROCs"]
    rows = []
    for chrom in CHROMS:
        d = load_json(DATA_ROOT / chrom / "results"
                       / f"{chrom}_classifier_results.json")
        if d is None:
            rows.append([chrom, "—", "—", "—", "—", "—"])
            continue
        real = d.get("real_aurocs", [])
        shuf = d.get("shuffled_aurocs", [])
        n_bins = d.get("n_classifier_bins", "?")
        real_mean = safe_mean(real)
        real_std = safe_std(real)
        shuf_mean = safe_mean(shuf)
        shuf_std = safe_std(shuf)
        rows.append([
            chrom, str(n_bins),
            f"{real_mean:.3f} ± {real_std:.3f}",
            f"{shuf_mean:.3f} ± {shuf_std:.3f}",
            f"+{real_mean - shuf_mean:.3f}",
            ", ".join(f"{x:.3f}" for x in real)[:60],
        ])
    write_table(rows, header, "table_s1_within_chrom",
                  "Table S1. Within-chromosome cardiac vs noncardiac AUROCs.")


def table_s2_cardiac_vs_skm() -> None:
    header = ["chromosome", "n_cardiac_only", "n_skm_only", "n_excluded",
              "real AUROC", "shuffled AUROC", "Δ"]
    rows = []
    for chrom in CHROMS:
        d = load_json(DATA_ROOT / chrom / "results" / f"{chrom}_cardiac_vs_skm.json")
        if d is None:
            rows.append([chrom, "—", "—", "—", "—", "—", "—"])
            continue
        real = d.get("real_aurocs", [])
        shuf = d.get("shuffled_aurocs", [])
        rm, sm = safe_mean(real), safe_mean(shuf)
        rows.append([
            chrom,
            str(d.get("n_cardiac_only", "?")),
            str(d.get("n_skm_only", "?")),
            str(d.get("n_shared_excluded", "?")),
            f"{rm:.3f}",
            f"{sm:.3f}",
            f"+{rm - sm:.3f}",
        ])
    write_table(rows, header, "table_s2_cardiac_vs_skm",
                  "Table S2. Cardiac vs skeletal muscle (strict, shared bins excluded). "
                  "Currently only computed on chr22.")


def table_s3_modality() -> None:
    header = ["chromosome", "DNase real AUROC", "DNase shuffled",
              "H3K27ac real AUROC", "H3K27ac shuffled",
              "Δ DNase", "Δ H3K27ac"]
    rows = []
    for chrom in CHROMS:
        d_dnase = load_json(DATA_ROOT / chrom / "results" / f"{chrom}_classifier_results.json")
        d_h3 = load_json(DATA_ROOT / f"{chrom}_h3k27ac" / "results" / f"{chrom}_classifier_results.json")
        dnase_real = safe_mean(d_dnase["real_aurocs"]) if d_dnase else float("nan")
        dnase_shuf = safe_mean(d_dnase["shuffled_aurocs"]) if d_dnase else float("nan")
        h3_real = safe_mean(d_h3["real_aurocs"]) if d_h3 else float("nan")
        h3_shuf = safe_mean(d_h3["shuffled_aurocs"]) if d_h3 else float("nan")
        rows.append([
            chrom,
            f"{dnase_real:.3f}", f"{dnase_shuf:.3f}",
            f"{h3_real:.3f}" if d_h3 else "—",
            f"{h3_shuf:.3f}" if d_h3 else "—",
            f"+{dnase_real - dnase_shuf:.3f}",
            f"+{h3_real - h3_shuf:.3f}" if d_h3 else "—",
        ])
    write_table(rows, header, "table_s3_modality",
                  "Table S3. DNase vs H3K27ac modality comparison "
                  "(cardiac vs noncardiac task).")


def table_s4_phase_d() -> None:
    header = ["chromosome", "n_disc_bins", "embedding (3072d)",
              "single-best-head", "9-track combo", "tissue-only (95)",
              "full 384-track", "Δ tissue−emb", "Δ 9-track−emb"]
    rows = []
    for chrom in CHROMS:
        d = load_json(DATA_ROOT / chrom / "results"
                       / f"{chrom}_phase_d_heads_comparison.json")
        if d is None:
            rows.append([chrom, "—", "—", "—", "—", "—", "—", "—", "—"])
            continue
        cmp_dict = d.get("comparison", {})
        emb = cmp_dict.get("embedding_real_mean", float("nan"))
        sbh = cmp_dict.get("single_best_head_auroc", float("nan"))
        sbh_name = cmp_dict.get("single_best_head_name", "")
        nine = cmp_dict.get("combo_real_mean", float("nan"))
        tiss = cmp_dict.get("fair_tissue_real_mean", float("nan"))
        full = cmp_dict.get("full_track_real_mean", float("nan"))
        rows.append([
            chrom,
            str(d.get("n_discriminative_bins", "?")),
            f"{emb:.3f}",
            f"{sbh:.3f} ({sbh_name})",
            f"{nine:.3f}",
            f"{tiss:.3f}",
            f"{full:.3f}",
            f"{tiss - emb:+.3f}",
            f"{nine - emb:+.3f}",
        ])
    write_table(rows, header, "table_s4_phase_d",
                  "Table S4. Phase D — embedding probe vs AG output heads "
                  "across chromosomes.")


def table_s5_phase_e() -> None:
    """Multi-biosample Phase E. Rows are biosample × chrom, all measurements
    in columns. Reads {chrom}_{biosample}_phase_e_holdout.json per cell."""
    header = [
        "biosample", "type", "chrom", "n_pos",
        "E.1 real", "E.1 shuf",
        "E.2 emb", "E.2 emb shuf",
        "E.2 9-track", "E.2 9-track shuf",
        "E.2 tissue-95", "E.2 tissue-95 shuf",
    ]
    rows = []
    for bio_name, bio_label, bio_type in HOLDOUT_BIOSAMPLES:
        for chrom in CHROMS:
            p = (DATA_ROOT / chrom / "results"
                 / f"{chrom}_{bio_name}_phase_e_holdout.json")
            d = load_json(p)
            if d is None:
                rows.append([bio_label, bio_type, chrom] + ["—"] * 9)
                continue

            e1 = d.get("e1_classifier_transfer", {}) or {}
            e2 = d.get("e2_representation_transfer", {}) or {}
            emb = e2.get("embedding", {}) or {}
            nine = e2.get("ag_9track_combo")
            tiss = e2.get("ag_tissue_only")

            # backward-compat: old single-biosample schema used n_myoblast_pos
            n_pos = d.get("n_pos", d.get("n_myoblast_pos", "?"))

            def fmt(v):
                if v is None:
                    return "—"
                if isinstance(v, float) and v != v:  # NaN check
                    return "—"
                return f"{v:.3f}"

            rows.append([
                bio_label, bio_type, chrom, str(n_pos),
                fmt(e1.get("real_auroc")),
                fmt(e1.get("shuffled_auroc")),
                fmt(emb.get("real_mean")),
                fmt(emb.get("shuf_mean")),
                fmt(nine.get("real_mean")) if nine else "—",
                fmt(nine.get("shuf_mean")) if nine else "—",
                fmt(tiss.get("real_mean")) if tiss else "—",
                fmt(tiss.get("shuf_mean")) if tiss else "—",
            ])

    write_table(rows, header, "table_s5_phase_e",
                  "Table S5. Phase E — held-out biosample results across "
                  "chromosomes. Three biosamples (substantia_nigra "
                  "UBERON:0002038 ENCSR222XKC; cardiac_myoblast CL:0010021 "
                  "ENCSR000EMV; NCI-H510A EFO:0006693 ENCSR295UEC), each "
                  "absent from AG's 305-track DNase output catalog. E.1 = "
                  "transfer of chromosome-cardiac classifier to held-out "
                  "biosample peaks (zero-shot). E.2 = fresh L2 linear probe "
                  "trained on biosample peak labels using the embedding "
                  "(3072d) or AG track baselines (9-track combo, 95-track "
                  "tissue panel). Shuffled-label controls in adjacent "
                  "columns. n_pos = number of bins overlapping a biosample "
                  "peak.")


def table_s6_q1_specificity() -> None:
    """Phase B Q1: per-tissue × per-chrom AUROC."""
    tissues = ["brain", "liver", "kidney", "skeletal_muscle", "lung"]
    header = ["tissue"] + [f"{c} real" for c in CHROMS] + \
             [f"{c} shuffled" for c in CHROMS] + ["mean Δ"]
    rows = []
    for tissue in tissues:
        real_means, shuf_means = [], []
        for chrom in CHROMS:
            p = DATA_ROOT / chrom / "results" / f"{chrom}_{tissue}_vs_other.json"
            d = load_json(p)
            if d is None:
                real_means.append(float("nan"))
                shuf_means.append(float("nan"))
                continue
            real_means.append(safe_mean(d.get("real_aurocs", [])))
            shuf_means.append(safe_mean(d.get("shuffled_aurocs", [])))
        valid_deltas = [r - s for r, s in zip(real_means, shuf_means)
                          if r == r and s == s]
        mean_delta = safe_mean(valid_deltas)
        rows.append([
            tissue,
            *[f"{r:.3f}" if r == r else "—" for r in real_means],
            *[f"{s:.3f}" if s == s else "—" for s in shuf_means],
            f"+{mean_delta:.3f}" if mean_delta == mean_delta else "—",
        ])
    write_table(rows, header, "table_s6_q1_specificity",
                  "Table S6. Phase B Q1 — per-tissue specificity "
                  "(tissue-vs-other) across chromosomes.")


def main() -> None:
    table_s1_within_chrom()
    table_s2_cardiac_vs_skm()
    table_s3_modality()
    table_s4_phase_d()
    table_s5_phase_e()
    table_s6_q1_specificity()


if __name__ == "__main__":
    main()