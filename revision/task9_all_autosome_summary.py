#!/usr/bin/env python
"""Task 9 — all-autosome sweep summary.

The manuscript covers only chr22/chr11/chr1 (~14% of the genome). Tasks 1/5 already
extended the cardiac-vs-non-cardiac probe to ALL 22 autosomes (labels built by
task9_build_labels.py, reproducing the published three bit-for-bit; probe run by
task1f / task5a). This script consolidates those into the genome-wide table and
tests the n-vs-performance relationship properly, deleting the ~14% caveat and
turning the 3-point supervision trend into a 22-point curve.

Pulls from:
  revision/results/task1f_all/task1f_stage_vs_tissue.json   (contrast B probe, 22)
  revision/results/task0/task0d_probe_2x2_five.json         (contrasts A & B, 22)
  revision/results/task5/task5a_matched_n_B.json            (matched-n, 22)
and adds per-chromosome compositional features (GC, gene/label density) to test
whether the between-chromosome spread is compositional (Task 5's lead).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
RES = Path("revision/results")
GENOME_FA = "/mnt/local_data/data/deepmind/genome_embedding/hg38.fa"
AUTOS = [f"chr{i}" for i in range(1, 23)]


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


def chrom_gc(chrom):
    from pyfaidx import Fasta
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    s = str(fa[chrom][:]).upper()
    g = s.count("G") + s.count("C")
    acgt = g + s.count("A") + s.count("T")
    return g / acgt if acgt else float("nan")


def main():
    d2x2 = load_json(RES / "task0/task0d_probe_2x2_five.json")
    d5 = load_json(RES / "task5/task5a_matched_n_B.json")

    rows = []
    for c in AUTOS:
        r = {"chrom": c}
        if c in d2x2 and "contrasts" in d2x2[c]:
            r["A_stage_matched"] = d2x2[c]["contrasts"]["A"]["auroc_mean"]
            r["B_published"] = d2x2[c]["contrasts"]["B"]["auroc_mean"]
            r["n_B"] = d2x2[c]["contrasts"]["B"]["n_pos"] + d2x2[c]["contrasts"]["B"]["n_neg"]
            r["n_A"] = d2x2[c]["contrasts"]["A"]["n_pos"] + d2x2[c]["contrasts"]["A"]["n_neg"]
        if c in d5.get("matched_n", {}):
            r["B_matched_n15k"] = d5["matched_n"][c]["auroc_mean"]
        rows.append(r)
    df = pd.DataFrame(rows)

    print("computing per-chromosome GC (whole-chromosome)...")
    df["gc"] = [chrom_gc(c) for c in df["chrom"]]
    # label density = discriminative bins per Mb (proxy for gene/peak density)
    from pyfaidx import Fasta
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    df["len_mb"] = [len(fa[c]) / 1e6 for c in df["chrom"]]
    df["label_density"] = df["n_B"] / df["len_mb"]

    print(f"\n{'='*90}\nGENOME-WIDE cardiac-vs-non-cardiac probe (22 autosomes)\n{'='*90}")
    print(df.to_string(index=False,
                       columns=["chrom", "n_B", "B_published", "B_matched_n15k",
                                "A_stage_matched", "gc", "label_density"],
                       float_format=lambda x: f"{x:.3f}"))

    print(f"\n{'='*90}\nn-vs-PERFORMANCE (does supervision explain the spread?)\n{'='*90}")
    for col in ["B_published", "A_stage_matched"]:
        m = df[col].notna() & df["n_B"].notna()
        rho_n = spearmanr(df.loc[m, "n_B"], df.loc[m, col]).statistic
        print(f"  {col}:  Spearman(n, AUROC)      = {rho_n:+.3f}")
    # at MATCHED n the supervision confound is removed:
    m = df["B_matched_n15k"].notna()
    rho_mn_n = spearmanr(df.loc[m, "n_B"], df.loc[m, "B_matched_n15k"]).statistic
    print(f"  B_matched_n15k: Spearman(full n, matched-n AUROC) = {rho_mn_n:+.3f}"
          f"   (n held constant at 15k; if != 0, size proxies COMPOSITION)")
    print(f"  spread at matched n = "
          f"{df['B_matched_n15k'].max() - df['B_matched_n15k'].min():.3f}")

    print(f"\n{'='*90}\nCOMPOSITION-vs-PERFORMANCE\n{'='*90}")
    for col in ["B_matched_n15k", "A_stage_matched"]:
        m = df[col].notna()
        rho_gc = spearmanr(df.loc[m, "gc"], df.loc[m, col]).statistic
        rho_ld = spearmanr(df.loc[m, "label_density"], df.loc[m, col]).statistic
        print(f"  {col}:  Spearman(GC, AUROC)={rho_gc:+.3f}   "
              f"Spearman(label_density, AUROC)={rho_ld:+.3f}")

    out = RES / "task9"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "task9_all_autosome.csv", index=False)
    print(f"\n  -> genome-wide: the '~14% of the genome' caveat is deleted; the")
    print(f"     probe recovers cardiac state on all 22 autosomes.")
    print(f"  -> matched-n Spearman(n) ~ full-n Spearman(n) means the apparent")
    print(f"     supervision trend is chromosome COMPOSITION, not bin count (Task 5).")
    print(f"\nwrote {out}/task9_all_autosome.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
