#!/usr/bin/env python
"""Task 7 — is the classifier-transfer pattern developmental biology, or a
generic-accessibility confound?

THE MANUSCRIPT'S STORY (p.7). The chromosome-cardiac probe, applied without
retraining to each held-out biosample's peaks, transfers better to substantia
nigra (mature brain tissue) than to cardiac myoblast (developmental progenitor),
and inverts (below chance) on chr22 for all three. Interpreted as: the cardiac
probe carries a broad regulatory-state component shared by MATURE tissues, plus a
developmental distinction.

REVIEWER 1'S ALTERNATIVE. Class prevalence, peak properties, chromosome
composition. "The common pattern across all three samples, with poor or inverted
transfer on chr22 and better on chr11/chr1, points at least as strongly to a
chromosome-specific compositional factor."

Two independent confirmations already in hand:
  * Task 5: chr22 is compositionally peculiar (gene-dense/high-GC), not
    supervision-limited -- and the chr22 inversion here is shared by ALL THREE
    biosamples, i.e. a chromosome effect, not a biosample effect.
  * Task 6: local sequence composition (GC/CpG/k-mer) is itself discriminative and
    reproduces the chromosome ordering.

THE DECISIVE TEST. Replace the cardiac probe score with a GENERIC-ACCESSIBILITY
score that uses NO cardiac information, and see whether it reproduces the transfer
pattern:
    (a) n_catalog_open  = # of the 9 training-panel biosamples with a peak at the
                          bin (generic openness)
    (b) mean_dnase      = mean predicted DNase signal across all 305 AG tracks
                          (pan-tissue accessibility; ZERO cardiac specificity)
    (c) GC / CpG-o/e    = promoter/CpG-island character of the local sequence
For each: transfer AUROC = auc(biosample_peak, that score), on all chrom bins.

If a pan-tissue openness score reproduces (i) the chr22 inversion and (ii) the
substantia-nigra > cardiac-myoblast ordering, the developmental interpretation is
not supported: the transfer measures how much a biosample's peaks fall in
generically-open regions, not cardiac-specific developmental sharing.

Also reports, per biosample, the mean generic-openness AT ITS OWN PEAKS -- the
direct quantity the ordering should track under the confound hypothesis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
GENOME_FA = "/mnt/local_data/data/deepmind/genome_embedding/hg38.fa"
CATALOG_9 = ["heart_left_ventricle", "heart_right_ventricle",
             "heart_right_atrium", "heart_left_atrium",
             "liver", "brain", "kidney", "skeletal_muscle", "lung"]
HOLDOUTS = ["cardiac_myoblast", "substantia_nigra", "nci_h510a"]
BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


def auroc(score, y):
    y = y.astype(int)
    p = int(y.sum()); n = int(y.size - p)
    if p < 20 or n < 20:
        return float("nan")
    r = rankdata(score)
    return (float(r[y == 1].sum()) - p * (p + 1) / 2.0) / (p * n)


def mean_dnase_per_bin(chrom):
    """Streamed mean over the 305 real AG DNase tracks, per bin."""
    pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
    if not pp.exists():
        return None
    pf = pq.ParquetFile(pp)
    ids, means = [], []
    for b in pf.iter_batches(batch_size=20_000, columns=["bin_id", "dnase_tracks"]):
        d = b.to_pydict()
        for bid, v in zip(d["bin_id"], d["dnase_tracks"]):
            arr = np.asarray(v, dtype=np.float32)[:305]
            ids.append(bid); means.append(float(arr.mean()))
    return pd.DataFrame({"bin_id": ids, "mean_dnase": means})


def gc_cpg_per_bin(chrom, starts, half=1024):
    from pyfaidx import Fasta
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    Lc = len(fa[chrom])
    gc = np.zeros(len(starts), np.float32)
    cpg = np.zeros(len(starts), np.float32)
    for i, s in enumerate(starts):
        c = int(s) + 64
        seq = fa[chrom][max(0, c - half):min(Lc, c + half)]
        a = np.frombuffer(seq.encode(), "S1")
        n = max(len(a), 1)
        g = (a == b"G").sum(); cc = (a == b"C").sum()
        gc[i] = (g + cc) / n
        cg = ((a[:-1] == b"C") & (a[1:] == b"G")).sum()
        exp = cc * g / n if n else 0
        cpg[i] = cg / exp if exp > 0 else 0.0
    return gc, cpg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--out", default="revision/results/task7")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # published cardiac-probe transfer AUROCs (from phase_e results) for reference
    probe_transfer = {}
    for c in a.chroms:
        probe_transfer[c] = {}
        for bio in HOLDOUTS:
            p = DATA_ROOT / c / "results" / f"{c}_{bio}_phase_e_holdout.json"
            if p.exists():
                d = json.loads(p.read_text())
                probe_transfer[c][bio] = d.get(
                    "e1_classifier_transfer", {}).get("real_auroc")

    rep = {}
    for chrom in a.chroms:
        print(f"\n{'='*88}\n{chrom}\n{'='*88}", flush=True)
        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet")
        n_open = lab[[f"{n}_in_peak" for n in CATALOG_9]].sum(axis=1).values
        base = lab[["bin_id", "start"]].copy()
        base["n_open"] = n_open

        md = mean_dnase_per_bin(chrom)
        if md is not None:
            base = base.merge(md, on="bin_id", how="left")
        else:
            base["mean_dnase"] = np.nan

        gc, cpg = gc_cpg_per_bin(chrom, base["start"].values)
        base["gc"] = gc; base["cpg"] = cpg

        # correlations among the generic-openness scores
        m = base["mean_dnase"].notna().values
        corr_open_dnase = float(np.corrcoef(
            base["n_open"].values[m], base["mean_dnase"].values[m])[0, 1])
        print(f"  corr(n_open, mean_dnase) = {corr_open_dnase:.3f}   "
              f"corr(n_open, GC) = "
              f"{np.corrcoef(base['n_open'], base['gc'])[0,1]:.3f}")

        chrom_rep = {"corr_nopen_meandnase": corr_open_dnase, "biosamples": {}}
        print(f"\n  {'biosample':>17s} {'probe':>7s} | {'n_open':>7s} "
              f"{'meanDNase':>9s} {'GC':>6s} {'CpG':>6s} | "
              f"{'openAtPeak':>10s}")
        for bio in HOLDOUTS:
            hp = DATA_ROOT / chrom / "labels" / f"{chrom}_{bio}_holdout_labels.parquet"
            if not hp.exists():
                continue
            hd = pd.read_parquet(hp)[["bin_id", f"{bio}_peak"]]
            df = base.merge(hd, on="bin_id", how="inner")
            y = df[f"{bio}_peak"].values.astype(int)
            mm = df["mean_dnase"].notna().values

            t_open = auroc(df["n_open"].values, y)
            t_dnase = auroc(df["mean_dnase"].values[mm], y[mm])
            t_gc = auroc(df["gc"].values, y)
            t_cpg = auroc(df["cpg"].values, y)
            # generic openness AT this biosample's own peaks (mean n_open there)
            open_at_peak = float(df.loc[y == 1, "n_open"].mean())
            pr = probe_transfer.get(chrom, {}).get(bio)

            chrom_rep["biosamples"][bio] = {
                "probe_transfer": pr, "transfer_n_open": t_open,
                "transfer_mean_dnase": t_dnase, "transfer_gc": t_gc,
                "transfer_cpg": t_cpg, "n_pos": int(y.sum()),
                "mean_openness_at_peaks": open_at_peak}
            prs = f"{pr:.3f}" if pr is not None else "  -  "
            print(f"  {bio:>17s} {prs:>7s} | {t_open:7.3f} {t_dnase:9.3f} "
                  f"{t_gc:6.3f} {t_cpg:6.3f} | {open_at_peak:10.2f}")
        rep[chrom] = chrom_rep
        (out / "task7_transfer_confound.json").write_text(json.dumps(rep, indent=2))

    # ---- verdict ----
    print(f"\n{'='*88}\nDOES GENERIC OPENNESS REPRODUCE THE TRANSFER PATTERN?\n{'='*88}")
    print("  (1) chromosome effect: is chr22 inverted for the openness scores too?")
    for score in ["probe_transfer", "transfer_mean_dnase", "transfer_n_open"]:
        vals = {}
        for c in a.chroms:
            vs = [rep[c]["biosamples"][b][score]
                  for b in HOLDOUTS if b in rep[c]["biosamples"]
                  and rep[c]["biosamples"][b][score] is not None]
            vals[c] = np.mean(vs) if vs else float("nan")
        print(f"    {score:>20s}: " + "  ".join(
            f"{c}={vals[c]:.3f}" for c in a.chroms))

    print("\n  (2) biosample ordering on chr11 (paper: sn > nci > cm):")
    if "chr11" in rep:
        for score in ["probe_transfer", "transfer_mean_dnase", "transfer_n_open"]:
            b = rep["chr11"]["biosamples"]
            order = sorted([bb for bb in HOLDOUTS if bb in b],
                           key=lambda x: -(b[x][score] or 0))
            print(f"    {score:>20s}: " + " > ".join(
                f"{o}({b[o][score]:.3f})" for o in order))

    print("\n  If mean_dnase / n_open (pan-tissue openness, NO cardiac info)")
    print("  reproduce BOTH the chr22 inversion and the biosample ordering, the")
    print("  developmental interpretation is a generic-accessibility confound.")
    print(f"\nwrote {out}/task7_transfer_confound.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
