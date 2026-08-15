#!/usr/bin/env python
"""Task 9b — audit NaNs in the AG embedding parquets.

chr4 blew up LogisticRegression with "Input X contains NaN". Before dropping or
imputing anything we establish (a) how many bins, (b) whether they are confined
to assembly gaps (runs of N in hg38, where a one-hot encoding is all-zero and the
model output is meaningless), and (c) whether the three PUBLISHED chromosomes are
affected -- i.e. whether any published number was computed over NaN bins.

Reports per chromosome:
  - n bins, n bins with any NaN, whether NaN rows are fully or partially NaN
  - the N-fraction of the underlying hg38 sequence for NaN vs clean bins
  - how many NaN bins fall in the analysis sets (cardiac_consistent /
    noncardiac_only / RA-specific / LA-specific)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
GENOME_FA = "/mnt/local_data/data/deepmind/genome_embedding/hg38.fa"


def scan(chrom: str) -> dict:
    ep = DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet"
    pf = pq.ParquetFile(ep)
    nan_ids, nan_frac, n_bins = [], [], 0
    for batch in pf.iter_batches(batch_size=50_000,
                                 columns=["bin_id", "embedding"]):
        d = batch.to_pydict()
        ids = d["bin_id"]
        flat = np.asarray(
            batch.column("embedding").flatten().to_numpy(zero_copy_only=False),
            dtype=np.float32)
        M = flat.reshape(len(ids), -1)
        bad = np.isnan(M).any(axis=1)
        n_bins += len(ids)
        if bad.any():
            idx = np.flatnonzero(bad)
            for i in idx:
                nan_ids.append(ids[i])
                nan_frac.append(float(np.isnan(M[i]).mean()))
    return {"chrom": chrom, "n_bins": n_bins, "n_nan_bins": len(nan_ids),
            "nan_ids": nan_ids, "nan_frac": nan_frac}


def n_fraction(chrom: str, bin_ids: list[str], sample: int = 300) -> float:
    """Fraction of the hg38 sequence under these bins that is N."""
    from pyfaidx import Fasta
    if not bin_ids:
        return float("nan")
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(bin_ids), size=min(sample, len(bin_ids)), replace=False)
    tot = nn = 0
    for i in pick:
        _, span = bin_ids[i].split(":")
        s, e = span.split("-")
        seq = fa[chrom][int(s) - 1: int(e)]
        tot += len(seq)
        nn += seq.count("N")
    return nn / tot if tot else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr4"])
    ap.add_argument("--out", default="revision/results/task9")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    chroms = ([f"chr{i}" for i in range(1, 23)] if a.chroms == ["all"]
              else a.chroms)
    rep = {}
    for chrom in chroms:
        r = scan(chrom)
        pct = 100 * r["n_nan_bins"] / r["n_bins"]
        print(f"\n{chrom}: {r['n_nan_bins']}/{r['n_bins']} bins with NaN "
              f"({pct:.4f}%)")

        entry = {"n_bins": r["n_bins"], "n_nan_bins": r["n_nan_bins"],
                 "pct_nan": pct}

        if r["n_nan_bins"]:
            fr = np.array(r["nan_frac"])
            entry["nan_frac_min"] = float(fr.min())
            entry["nan_frac_max"] = float(fr.max())
            entry["frac_rows_fully_nan"] = float((fr == 1.0).mean())
            print(f"  NaN coverage within a bad row: "
                  f"min={fr.min():.3f} max={fr.max():.3f}  "
                  f"fully-NaN rows={(fr == 1.0).mean() * 100:.1f}%")

            nfrac_bad = n_fraction(chrom, r["nan_ids"])
            entry["hg38_N_fraction_of_nan_bins"] = nfrac_bad
            print(f"  hg38 N-fraction under NaN bins : {nfrac_bad:.4f}")

            # a clean-bin control
            lp = DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet"
            if lp.exists():
                lab = pd.read_parquet(lp)
                clean = lab.loc[~lab["bin_id"].isin(set(r["nan_ids"])),
                                "bin_id"].tolist()
                nfrac_ok = n_fraction(chrom, clean)
                entry["hg38_N_fraction_of_clean_bins"] = nfrac_ok
                print(f"  hg38 N-fraction under clean bins: {nfrac_ok:.4f}")

                bad = set(r["nan_ids"])
                m = lab["bin_id"].isin(bad).values
                n_nc = lab["n_noncardiac_in_peak"].values
                n_ct = lab["n_cardiac_train_in_peak"].values
                sets = {
                    "cardiac_consistent": lab["cardiac_consistent"].values,
                    "noncardiac_only": lab["noncardiac_only"].values,
                    "RA_specific": (lab["heart_right_atrium_in_peak"].values
                                    & (n_nc == 0) & (n_ct == 0)),
                    "LA_specific": (lab["heart_left_atrium_in_peak"].values
                                    & (n_nc == 0) & (n_ct == 0)),
                }
                entry["nan_in_analysis_sets"] = {
                    k: int((m & v).sum()) for k, v in sets.items()}
                print("  NaN bins landing in analysis sets: "
                      + ", ".join(f"{k}={int((m & v).sum())}"
                                  for k, v in sets.items()))
        rep[chrom] = entry

    (out / "task9b_nan_audit.json").write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {out/'task9b_nan_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
