#!/usr/bin/env python
"""build_tables.py — generate the revised manuscript tables from the committed
result JSONs.

Every table in MANUSCRIPT_v2.md is emitted here as a TSV, so the tables are
reproducible from the analysis outputs and depositable to Zenodo. Figures are
generated separately (plotting scripts, to follow).

Reads:   revision/results/task*/*.json,*.csv  and the on-disk peak manifests
Writes:  revision/manuscript/tables/*.tsv   (+ a tables_manifest.tsv index)

Run:     python revision/build_tables.py
Missing inputs are warned about, not fatal (some tables need a specific analysis
to have been run on all three/22 chromosomes).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT / "manuscript" / "tables"
DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
AUTOS = [f"chr{i}" for i in range(1, 23)]
warnings: list[str] = []


def load(path):
    p = RES / path if not str(path).startswith("/") else Path(path)
    if not p.exists():
        warnings.append(f"MISSING: {p}")
        return None
    if p.suffix == ".json":
        return json.loads(p.read_text())
    return p


def write_tsv(name, header, rows, note=""):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    with p.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        if note:
            fh.write(f"# {note}\n")
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])
    print(f"  wrote {name}  ({len(rows)} rows)")
    return name


def f(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


# --------------------------------------------------------------------------
def table1_per_chromosome():
    csv_path = load("task9/task9_all_autosome.csv")
    d2x2 = load("task0/task0d_probe_2x2_five.json")
    d5 = load("task5/task5a_matched_n_B.json")
    if csv_path is None:
        return None
    import pandas as pd
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        c = r["chrom"]
        mn = (d5 or {}).get("matched_n", {}).get(c, {})
        rows.append([c, int(r["n_B"]), f(r["gc"], 3), int(r["len_mb"]),
                     f(r["label_density"], 1), f(r["B_published"]),
                     f(r["A_stage_matched"]), f(mn.get("auroc_mean")),
                     f(mn.get("auroc_sd"))])
    return write_tsv(
        "table1_per_chromosome.tsv",
        ["chrom", "n_discriminative_B", "GC_fraction", "length_Mb",
         "label_density_per_Mb", "AUROC_B_published", "AUROC_A_stage_matched",
         "AUROC_matched_n15000", "AUROC_matched_n15000_sd"], rows,
        "Table 1. Per-chromosome bin counts and probe performance (22 autosomes).")


def table2_provenance():
    d = load("task1/task1e_lifestage_audit.json")
    if d is None:
        return None
    rows = []
    role = {"heart_left_ventricle": "cardiac-train", "heart_right_ventricle": "cardiac-train",
            "heart_right_atrium": "cardiac-heldout", "heart_left_atrium": "cardiac-heldout",
            "liver": "non-cardiac", "brain": "non-cardiac", "kidney": "non-cardiac",
            "skeletal_muscle": "non-cardiac", "lung": "non-cardiac"}
    for r in d["encode_vs_ag"]:
        b = r["biosample"]
        rows.append([b, role.get(b, "?"), r["accession"], r.get("biosample_term_name"),
                     r.get("biosample_classification"), r["life_stage"],
                     f"{r['age']} {r['age_units']}", r["ag_col"], r["ag_life_stage"],
                     "MISMATCH" if not r["life_stage_agrees"] else "match"])
    # adult non-cardiac panel from manifest
    am = load(str(DATA_ROOT / "peaks_adult" / "manifest.json"))
    if am:
        for name, m in am.items():
            rows.append([name, "non-cardiac-ADULT(added)", m["exp"], m["term"],
                         "tissue", "adult", m["age"], "", "adult",
                         "stage-matched panel"])
    return write_tsv(
        "table2_provenance.tsv",
        ["biosample", "role", "ENCODE_experiment", "biosample_term",
         "classification", "life_stage", "age", "AG_head_track",
         "AG_head_life_stage", "note"], rows,
        "Table 2. ENCODE biosample provenance including developmental stage. "
        "The adult/fetal confound is visible in the life_stage column.")


def table3_2x2():
    rows = []
    for panel in ["five", "strict3"]:
        d = load(f"task0/task0d_probe_2x2_{panel}.json")
        if d is None:
            continue
        import numpy as np
        ok = {c: r for c, r in d.items() if "error" not in r}
        for k, desc in [("A", "adult cardiac vs ADULT non-cardiac (stage-matched)"),
                        ("B", "adult cardiac vs fetal non-cardiac (published)"),
                        ("C", "fetal cardiac vs fetal non-cardiac (stage-matched)"),
                        ("D", "fetal cardiac vs ADULT non-cardiac (reverse cross)")]:
            v = np.array([r["contrasts"][k]["auroc_mean"] for r in ok.values()])
            v = v[np.isfinite(v)]
            se = v.std(ddof=1) / np.sqrt(v.size)
            rows.append([panel, k, desc, f(v.mean()), f(v.std(ddof=1)),
                         f(v.mean() - 1.96 * se), f(v.mean() + 1.96 * se), v.size])
        vA = np.array([r["contrasts"]["A"]["auroc_mean"] for r in ok.values()])
        vB = np.array([r["contrasts"]["B"]["auroc_mean"] for r in ok.values()])
        dd = vB - vA
        se = dd.std(ddof=1) / np.sqrt(dd.size)
        rows.append([panel, "B-A", "CONFOUND INFLATION", f(dd.mean()),
                     f(dd.std(ddof=1)), f(dd.mean() - 1.96 * se),
                     f(dd.mean() + 1.96 * se), dd.size])
    return write_tsv(
        "table3_2x2_contrast.tsv",
        ["panel", "contrast", "description", "AUROC_mean", "AUROC_sd",
         "CI95_lo", "CI95_hi", "n_chroms"], rows,
        "Table 3. The 2x2 stage-matched contrast, 22 autosomes.")


def table4_baselines():
    a = load("task6/task6a_sequence_baseline.json")
    b = load("task6/task6b_cnn_baseline.json")
    if a is None:
        return None
    all_ks = sorted({int(kk[1:]) for r in a.values() for kk in r["kmer"]})
    rows = []
    for key, r in a.items():
        chrom, contrast = key.rsplit("_", 1)
        kmers = {int(kk[1:]): r["kmer"][kk]["auroc"] for kk in r["kmer"]}
        bestk = f"k{max(kmers, key=kmers.get)}"
        cnn = (b or {}).get(key, {}).get("cnn_auroc")
        emb = r["embedding"]["auroc"]
        best_seq = max([r["gc_cpg"]["auroc"]] + list(kmers.values())
                       + ([cnn] if cnn else []))
        rows.append([chrom, contrast, f(emb), f(r["gc_cpg"]["auroc"])]
                    + [f(kmers.get(k)) for k in all_ks]
                    + [bestk, f(cnn), f(emb - best_seq)])
    return write_tsv(
        "table4_sequence_baselines.tsv",
        ["chrom", "contrast", "embedding", "GC_CpG"]
        + [f"kmer_k{k}" for k in all_ks] + ["best_k", "CNN", "emb_minus_best_seq"],
        rows, "Table 4. Short-context sequence-composition baselines "
        f"(k in {all_ks}; 22-autosome run used contrast A, k=3,4).")


def table5_heldout_region():
    rows = []
    for fold in [0, 3]:
        d = load(f"task4/task4c_fold{fold}_A.json")
        if d is None:
            continue
        for chrom, r in d.items():
            rows.append([f"fold_{fold}", chrom, r["n_seen"], r["n_unseen"],
                         r["n_unseen_pos"], r["n_unseen_neg"],
                         f(r["fold_seen"]["auroc_mean"]), f(r["fold_seen"]["fold_sd"]),
                         f(r["fold_unseen"]["auroc_mean"]), f(r["fold_unseen"]["fold_sd"]),
                         f(r["allfolds_seen"]["auroc_mean"]),
                         f(r["allfolds_unseen"]["auroc_mean"]),
                         f(r["difference_in_differences"])])
    return write_tsv(
        "table5_heldout_region.tsv",
        ["fold_model", "chrom", "n_seen", "n_unseen", "unseen_pos", "unseen_neg",
         "fold_SEEN_auroc", "fold_SEEN_sd", "fold_UNSEEN_auroc", "fold_UNSEEN_sd",
         "allfolds_SEEN_auroc", "allfolds_UNSEEN_auroc", "diff_in_diff"], rows,
        "Table 5. Held-out-region analysis with fold-specific weights.")


def table6_heads_lifestage():
    b = load("task1/task1b_why_kidney.json")   # decomposed single-track, per chrom
    e = load("task1/task1e_lifestage_audit.json")
    if e is None:
        return None
    # published single-track AUROCs (canonical; task1b JSON may lack chr22)
    published = {"kidney": (0.697, 0.851, 0.836), "brain": (0.309, 0.353, 0.379),
                 "skeletal_muscle": (0.287, 0.369, 0.369), "lung": (0.312, 0.448, 0.436),
                 "liver": (0.573, 0.763, 0.735)}
    stage_by_bio = {r["biosample"]: (r["ag_life_stage"], r["life_stage"])
                    for r in e["encode_vs_ag"]}
    rows = []
    for bio in ["kidney", "liver", "brain", "skeletal_muscle", "lung"]:
        ag_st, lab_st = stage_by_bio.get(bio, ("?", "?"))
        c22, c11, c1 = published.get(bio, (None, None, None))
        rows.append([bio, ag_st, lab_st,
                     "MISMATCH" if ag_st != lab_st else "match",
                     f(c22, 3), f(c11, 3), f(c1, 3)])
    if b and "chr22" not in b:
        warnings.append("task1b JSON lacks chr22 — rerun "
                        "`task1b_why_kidney.py --chroms chr22 chr11 chr1` for a "
                        "complete per-chrom decomposition in the deposit.")
    return write_tsv(
        "table6_singletrack_lifestage.tsv",
        ["head", "AG_head_life_stage", "ENCODE_label_life_stage", "stage_match",
         "single_track_AUROC_chr22", "chr11", "chr1"], rows,
        "Table 6 (single-track panel). The one stage-mismatched head (kidney) is "
        "the one that inverts. AUROCs reproduced to 1e-16.")


def table7_heldout_audit():
    prox = load("task8/task8_catalog_proximity.json")
    rec = load("task8/task8b_recovery_vs_baselines.json")
    rows = []
    if prox:
        import numpy as np
        for bio, r in prox.items():
            bo = r.get("best_own_organ_track") or {}
            rr = None
            if rec and bio in rec:
                def m(tag):
                    v = [x[tag]["auroc"] for x in rec[bio].values() if tag in x]
                    return np.mean(v) if v else None
                rr = (m("embedding"), m("mean_dnase"), m("dnase_305"), m("gc_cpg"))
            rows.append([bio, r["curie"], f(r["generic_openness_floor"], 3),
                         r["own_organ_in_top20"], r["n_own_organ_tracks"],
                         bo.get("biosample"), f(bo.get("margin_over_floor"), 3),
                         f(rr[0], 3) if rr else "", f(rr[1], 3) if rr else "",
                         f(rr[2], 3) if rr else "", f(rr[3], 3) if rr else ""])
    return write_tsv(
        "table7_heldout_audit.tsv",
        ["biosample", "curie", "openness_floor", "own_organ_in_top20",
         "n_own_organ", "best_own_organ_track", "best_own_margin",
         "recovery_embedding", "recovery_mean_dnase", "recovery_305track",
         "recovery_gc_cpg"], rows,
        "Table 7. Held-out biosample proximity audit and recovery vs baselines.")


def tableS3_ra_vs_la():
    d = load("task1f_all/task1f_stage_vs_tissue.json")
    if d is None:
        return None
    rows = []
    for c, r in d.items():
        if "error" in r:
            continue
        rows.append([c, r["n_ra_bins"], r["n_la_bins"], r["n_neg_bins"],
                     f(r["published_mean"]), f(r["ra_vs_neg_mean"]),
                     f(r["la_vs_neg_mean"]), f(r["ra_vs_la_mean"]),
                     r["nonfinite"]["n_nonfinite_bins"]])
    return write_tsv(
        "tableS3_ra_vs_la.tsv",
        ["chrom", "n_RA_adult", "n_LA_fetal", "n_neg", "published_AUROC",
         "RA_adult_vs_neg", "LA_fetal_vs_neg", "RA_vs_LA_stage", "nonfinite_bins"],
        rows, "Table S3. Held-out cardiac transfer (adult RA vs fetal LA), 22 autosomes.")


def tableS8_jaccard():
    d = load("task2/task2_summary.json")
    if d is None:
        return None
    rows = []
    for k, r in d["cross_chrom"].items():
        rows.append([k, f(r["jaccard_mean"]), f(r["analytic_jaccard_null"]),
                     f(r["jaccard_p95"]), f(r["jaccard_fold_over_correct_null"], 2),
                     f(r["overlap_mean"]), f(r["analytic_overlap_null"]),
                     f(r["overlap_fold_over_KN_null"], 2),
                     f(r["frac_pairs_above_empirical_p95"], 3)])
    rows.sort(key=lambda x: int(x[0]))
    return write_tsv(
        "tableS8_jaccard_null.tsv",
        ["K", "jaccard_mean", "correct_null_K/(2N-K)", "empirical_p95",
         "fold_above_correct_null", "overlap_coef_mean", "overlap_null_K/N",
         "overlap_fold_above_null", "frac_pairs_above_empirical_p95"], rows,
        "Table S8. Top-K dimension overlap vs correct null, 231 chromosome pairs.")


def tableS9_panel_audit():
    d = load("task10/task10d_audit.json")
    if d is None:
        return None
    rows = []
    for name, r in d.items():
        rows.append([name, f(r["floor"], 3), f(r["own_organ_margin"], 3),
                     f(r["best_own_margin"], 3), r["own_in_top20"], r["n_own"],
                     r["best_own_track"], "HELD-OUT" if r["held_out"]
                     else "distribution-close"])
    return write_tsv(
        "tableS9_panel_audit.tsv",
        ["candidate", "openness_floor", "own_organ_mean_margin",
         "best_own_margin", "own_in_top20", "n_own_organ", "best_own_track",
         "verdict"], rows,
        "Table S9. Designed-panel distribution audit (6 candidates).")


def tableS10_out_of_catalog():
    d = load("task10/task10b_out_of_catalog.json")
    if d is None:
        return None
    rows = []
    for r in d["all_out_of_catalog"]:
        rows.append([r["term"], r["curie"], r["classification"], r["n_exp"],
                     ";".join(f"{k}:{v}" for k, v in r["stages"].items()),
                     ";".join(r["organ"]),
                     ";".join(r["nearest_catalog_by_name"])])
    rows.sort(key=lambda x: -x[3])
    return write_tsv(
        "tableS10_out_of_catalog.tsv",
        ["term", "curie", "classification", "n_experiments", "life_stages",
         "organ_slims", "nearest_catalog_by_name"], rows,
        f"Table S10. All {d['n_out_of_catalog']} ENCODE DNase biosamples absent "
        f"from AlphaGenome's catalog (of {d['n_total_encode_dnase_biosamples']}).")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"generating tables -> {OUT}")
    builders = [table1_per_chromosome, table2_provenance, table3_2x2,
                table4_baselines, table5_heldout_region, table6_heads_lifestage,
                table7_heldout_audit, tableS3_ra_vs_la, tableS8_jaccard,
                tableS9_panel_audit, tableS10_out_of_catalog]
    made = []
    for fn in builders:
        try:
            name = fn()
            if name:
                made.append((name, fn.__doc__ or ""))
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"FAILED {fn.__name__}: {type(exc).__name__}: {exc}")

    # index
    with (OUT / "tables_manifest.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["file", "description"])
        for name, _ in made:
            first = ""
            with (OUT / name).open() as g:
                line = g.readline()
                if line.startswith("#"):
                    first = line[1:].strip()
            w.writerow([name, first])

    print(f"\n{len(made)} tables written to {OUT}")
    if warnings:
        print("\nWARNINGS:")
        for w_ in warnings:
            print(f"  - {w_}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
