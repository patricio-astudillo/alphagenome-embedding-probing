#!/usr/bin/env python
"""Task 1e — is the kidney anomaly a developmental-stage mismatch?

Task 1d proved the local port is faithful to the API (305/305 columns match,
mean diag r=0.997), so AlphaGenome's adult-kidney DNase head genuinely prefers
cardiac chromatin to kidney chromatin on our bins.

Candidate mechanism. AG catalog track 262 is "kidney | tissue | ADULT". The
columns that beat it at predicting OUR kidney peaks -- 235 (renal pelvis), 280 /
281 (left / right kidney) -- are all EMBRYONIC. If the ENCODE experiment behind
our `kidney` label is fetal/embryonic tissue, then track 262 and our label are
simply different biology, and the "kidney head" was never being evaluated against
kidney chromatin of the matching developmental stage.

This script:
  1. pulls the ENCODE biosample life_stage / age for each of the 9 experiments;
  2. compares against the AG catalog's biosample_life_stage for the assumed track;
  3. re-scores every kidney-ish AG column (adult vs embryonic) on the strict
     kidney-specificity task and on kidney self-identification.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from scipy.stats import rankdata

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
META = DATA_ROOT / "track_metadata" / "track_metadata_dnase.json"
N_HUMAN = 305

CARDIAC = ["heart_left_ventricle", "heart_right_ventricle",
           "heart_right_atrium", "heart_left_atrium"]
NONCARDIAC = ["liver", "brain", "kidney", "skeletal_muscle", "lung"]
ALL9 = CARDIAC + NONCARDIAC
IDX = {"heart_left_ventricle": 257, "heart_right_ventricle": 256,
       "heart_right_atrium": 285, "heart_left_atrium": 255,
       "liver": 260, "brain": 221, "kidney": 262,
       "skeletal_muscle": 245, "lung": 253}

# Every catalog column whose biosample is kidney/renal/nephron.
KIDNEYISH = [55, 67, 80, 81, 206, 235, 262, 280, 281, 284, 296, 297, 298, 299]


def auroc_from_ranks(r, y):
    n_p = int(y.sum()); n_n = int(y.size - n_p)
    if n_p == 0 or n_n == 0:
        return float("nan")
    return (float(r[y == 1].sum()) - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def encode_experiment_meta(acc: str) -> dict:
    url = f"https://www.encodeproject.org/experiments/{acc}/?frame=embedded"
    r = requests.get(url, headers={"accept": "application/json"}, timeout=60)
    r.raise_for_status()
    j = r.json()
    reps = j.get("replicates", []) or []
    bs = {}
    if reps:
        bs = (reps[0].get("library", {}) or {}).get("biosample", {}) or {}
    return {
        "accession": acc,
        "description": j.get("description", "")[:70],
        "biosample_term_name": (j.get("biosample_ontology") or {}).get("term_name"),
        "biosample_classification": (j.get("biosample_ontology") or {}).get("classification"),
        "life_stage": bs.get("life_stage"),
        "age": bs.get("age"),
        "age_units": bs.get("age_units"),
    }


def load(chrom):
    tab = pq.read_table(
        DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet",
        columns=["bin_id", "dnase_tracks"])
    bin_ids = tab.column("bin_id").to_pylist()
    flat = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
        zero_copy_only=False).astype(np.float32)
    X = flat.reshape(len(bin_ids), -1)[:, :N_HUMAN]
    lab = pd.read_parquet(
        DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet")
    order = pd.DataFrame({"bin_id": bin_ids, "row": np.arange(len(bin_ids))})
    lab = lab.merge(order, on="bin_id", how="inner")
    return X[lab["row"].values], lab.drop(columns=["row"]).reset_index(drop=True)


def main():
    out = Path("revision/results/task1"); out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((DATA_ROOT / "chr22" / "peaks" / "summary.json").read_text())
    catalog = {int(e["track_index"]): e for e in json.loads(META.read_text())}

    # --- 1. ENCODE life stage vs AG catalog life stage --------------------
    print("=== ENCODE label provenance vs AG catalog track ===")
    print(f"{'biosample':>22s} | {'ENCODE exp':>11s} {'ENCODE term':>26s} "
          f"{'ENCODE stage':>12s} {'age':>8s} | {'AG col':>6s} {'AG name':>22s} "
          f"{'AG stage':>10s}")
    rows = []
    for s in summary:
        name = s["name"]
        em = encode_experiment_meta(s["experiment"])
        col = IDX[name]
        ag = catalog[col]
        agree = (em["life_stage"] or "?") == (ag.get("biosample_life_stage") or "?")
        rows.append({**em, "biosample": name, "ag_col": col,
                     "ag_name": ag["biosample_name"],
                     "ag_life_stage": ag.get("biosample_life_stage"),
                     "life_stage_agrees": bool(agree)})
        flag = "" if agree else "   <-- STAGE MISMATCH"
        print(f"{name:>22s} | {em['accession']:>11s} "
              f"{str(em['biosample_term_name'])[:26]:>26s} "
              f"{str(em['life_stage']):>12s} "
              f"{str(em['age'])[:8]:>8s} | {col:6d} "
              f"{ag['biosample_name'][:22]:>22s} "
              f"{str(ag.get('biosample_life_stage')):>10s}{flag}")

    # --- 2. re-score every kidney-ish AG column ---------------------------
    print("\n=== every kidney/renal AG column, scored on OUR kidney label ===")
    res_cols = {}
    for chrom in ["chr22", "chr11"]:
        X, lab = load(chrom)
        n = len(lab)
        peaks = {t: lab[f"{t}_in_peak"].values for t in ALL9}

        # strict kidney specificity: kidney-only vs any-other-only
        oth = np.zeros(n, bool)
        for o in ALL9:
            if o != "kidney":
                oth |= peaks[o]
        pos = peaks["kidney"] & ~oth
        neg = oth & ~peaks["kidney"]
        m = pos | neg
        y_spec = pos[m].astype(int)
        y_self = peaks["kidney"].astype(int)

        print(f"\n  {chrom}  (kidney-only n={int(pos.sum())}, "
              f"other-only n={int(neg.sum())})")
        print(f"    {'col':>4s} {'AG biosample':>34s} {'stage':>10s} "
              f"{'self-ID':>8s} {'strict spec':>12s}")
        cr = {}
        for j in KIDNEYISH:
            e = catalog[j]
            a_self = auroc_from_ranks(rankdata(X[:, j]), y_self)
            a_spec = auroc_from_ranks(rankdata(X[m, j]), y_spec)
            cr[j] = {"name": e["biosample_name"],
                     "life_stage": e.get("biosample_life_stage"),
                     "self_id_auroc": a_self, "strict_spec_auroc": a_spec}
            star = "  <-- the paper's kidney head" if j == 262 else ""
            print(f"    {j:4d} {e['biosample_name'][:34]:>34s} "
                  f"{str(e.get('biosample_life_stage')):>10s} "
                  f"{a_self:8.3f} {a_spec:12.3f}{star}")
        res_cols[chrom] = cr
        del X

    (out / "task1e_lifestage_audit.json").write_text(json.dumps(
        {"encode_vs_ag": rows, "kidneyish_columns": res_cols}, indent=2))
    print(f"\nwrote {out/'task1e_lifestage_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
