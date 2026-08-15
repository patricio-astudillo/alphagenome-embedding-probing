#!/usr/bin/env python
"""Task 1f — is the published probe keyed on CARDIAC IDENTITY or on
DEVELOPMENTAL STAGE?

Task 1e established that the published label set is perfectly confounded:

                    adult                        embryonic
    cardiac         LV(40y), RV(66y) [TRAIN]     LA(101d) [held-out]
                    RA(51y) [held-out]
    non-cardiac     -- EMPTY --                  liver(59d), brain(105d),
                                                 kidney(80d), skm(113d),
                                                 lung(112d)  [ALL NEGATIVES]

Every positive is adult. Every negative is fetal. The "adult non-cardiac" cell
is empty, so tissue and stage cannot be separated by the training contrast.

But heart_left_atrium is cardiac AND embryonic -- the one off-diagonal cell we
have. It is a held-out cardiac biosample, exactly like heart_right_atrium, which
is adult. So:

    a CARDIAC-identity probe should score RA-specific and LA-specific bins alike
      (both are cardiac, both held out)  -> AUROC(RA vs LA) ~ 0.5
    a STAGE probe should score adult RA high and fetal LA low
      -> AUROC(RA vs LA) >> 0.5, and LA vs the fetal negatives ~ 0.5 or below

We train the probe EXACTLY as published (AG embeddings, cardiac_consistent vs
noncardiac_only, coordinate-blocked CV, C=1.0, class_weight=balanced) and then
evaluate held-out cardiac bins that fall in the TEST blocks only.

Held-out-cardiac bin definitions (symmetric with cardiac_consistent, and
excluding bins already covered by the training hearts so this is a genuine
new-biosample test):

    RA_spec = RA_in_peak & (n_noncardiac == 0) & (n_cardiac_train == 0)
    LA_spec = LA_in_peak & (n_noncardiac == 0) & (n_cardiac_train == 0)

CAVEAT (stated up front, not buried): RA and LA differ in chamber, donor and
experiment as well as in stage. A gap between them is therefore *consistent with*
a stage effect but not proof of one in isolation. The clean fix is an adult
non-cardiac biosample to fill the empty cell -- see notes/task1.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
GENOME_FA = "/mnt/local_data/data/deepmind/genome_embedding/hg38.fa"

# published classifier config (configs/_base.yaml)
N_BLOCKS = 10
CV_TEST_BLOCKS = 2
CV_N_FOLDS = 5
RANDOM_STATE = 42
C = 1.0
CLASS_WEIGHT = "balanced"


def assign_blocks(starts: np.ndarray, n_blocks: int) -> np.ndarray:
    edges = np.linspace(starts.min(), starts.max() + 1, n_blocks + 1)
    return np.clip(np.searchsorted(edges, starts, side="right") - 1,
                   0, n_blocks - 1).astype(np.int32)


def fold_specs(n_blocks, cv_test_blocks, cv_n_folds, random_state):
    rng = np.random.default_rng(random_state)
    out = []
    for _ in range(cv_n_folds):
        test = set(rng.choice(np.arange(n_blocks), size=cv_test_blocks,
                              replace=False).tolist())
        out.append((set(range(n_blocks)) - test, test))
    return out


def load_embeddings_for(chrom: str, wanted: set[str]) -> tuple[np.ndarray, list[str]]:
    """Stream the embedding parquet, keeping only bins we need (memory-safe:
    chr1 in full would be ~24 GB)."""
    path = DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet"
    pf = pq.ParquetFile(path)
    rows, ids = [], []
    for batch in pf.iter_batches(batch_size=50_000,
                                 columns=["bin_id", "embedding"]):
        d = batch.to_pydict()
        for b, e in zip(d["bin_id"], d["embedding"]):
            if b in wanted:
                rows.append(np.asarray(e, dtype=np.float32))
                ids.append(b)
    return np.stack(rows), ids


def hg38_n_fraction(chrom: str, bin_ids: list[str], sample: int = 300) -> float:
    """Fraction of the underlying hg38 sequence that is N, over these bins.

    Non-finite embeddings are expected over assembly gaps: a run of N one-hots to
    an all-zero input, so the model output is meaningless there. This tells us
    whether that is in fact what we are dropping, or whether non-finite values are
    appearing over REAL sequence (which would be an extraction bug, not a gap).
    """
    if not bin_ids:
        return float("nan")
    try:
        from pyfaidx import Fasta
    except ImportError:
        return float("nan")
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(bin_ids), size=min(sample, len(bin_ids)), replace=False)
    tot = nn = 0
    for i in pick:
        try:
            _, span = bin_ids[i].split(":")
            s, e = span.split("-")
            seq = fa[chrom][int(s) - 1: int(e)]
        except Exception:
            continue
        tot += len(seq)
        nn += seq.count("N")
    return nn / tot if tot else float("nan")


def boot_auroc(y, s, n_boot=1000, seed=0):
    """Stratified bootstrap CI for an AUROC."""
    rng = np.random.default_rng(seed)
    p, n = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if p.size == 0 or n.size == 0:
        return float("nan"), float("nan")
    o = np.empty(n_boot)
    for b in range(n_boot):
        i = np.concatenate([rng.choice(p, p.size, True),
                            rng.choice(n, n.size, True)])
        o[b] = roc_auc_score(y[i], s[i])
    return tuple(float(v) for v in np.percentile(o, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--out", default="revision/results/task1")
    a = ap.parse_args()
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    for chrom in a.chroms:
      try:
        print(f"\n{'='*78}\n{chrom}\n{'='*78}", flush=True)
        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet")

        n_nc = lab["n_noncardiac_in_peak"].values
        n_ct = lab["n_cardiac_train_in_peak"].values
        keep = (lab["cardiac_consistent"] | lab["noncardiac_only"]).values
        y_all = lab["cardiac_consistent"].values.astype(int)

        # the two held-out cardiac biosamples, defined symmetrically
        ra = (lab["heart_right_atrium_in_peak"].values & (n_nc == 0) & (n_ct == 0))
        la = (lab["heart_left_atrium_in_peak"].values & (n_nc == 0) & (n_ct == 0))
        negs = lab["noncardiac_only"].values

        print(f"  RA-specific bins (adult,  51y): {ra.sum():6d}")
        print(f"  LA-specific bins (fetal, 101d): {la.sum():6d}")
        print(f"  noncardiac_only negatives     : {negs.sum():6d}  (all fetal)")

        need = keep | ra | la
        wanted = set(lab.loc[need, "bin_id"])
        print(f"  loading {len(wanted)} embeddings...")
        X, ids = load_embeddings_for(chrom, wanted)
        pos_of = {b: i for i, b in enumerate(ids)}
        row = lab.loc[need].reset_index(drop=True)
        idx = np.array([pos_of[b] for b in row["bin_id"]])
        X = X[idx]
        starts = row["start"].values
        blocks = assign_blocks(starts, N_BLOCKS)

        m_keep = row["cardiac_consistent"].values | row["noncardiac_only"].values
        m_ra = (row["heart_right_atrium_in_peak"].values
                & (row["n_noncardiac_in_peak"].values == 0)
                & (row["n_cardiac_train_in_peak"].values == 0))
        m_la = (row["heart_left_atrium_in_peak"].values
                & (row["n_noncardiac_in_peak"].values == 0)
                & (row["n_cardiac_train_in_peak"].values == 0))
        m_neg = row["noncardiac_only"].values
        y = row["cardiac_consistent"].values.astype(int)

        # ---- non-finite embeddings -------------------------------------
        # chr4 has bins whose embedding contains NaN. Never impute: identify,
        # diagnose (assembly gap vs extraction bug), report, drop.
        bad = ~np.isfinite(X).all(axis=1)
        nan_info = {"n_nonfinite_bins": int(bad.sum())}
        if bad.any():
            bad_ids = row.loc[bad, "bin_id"].tolist()
            in_sets = {"cardiac_consistent": int((bad & (y == 1) & m_keep).sum()),
                       "noncardiac_only": int((bad & m_neg).sum()),
                       "RA_specific": int((bad & m_ra).sum()),
                       "LA_specific": int((bad & m_la).sum())}
            n_bad = hg38_n_fraction(chrom, bad_ids)
            n_ok = hg38_n_fraction(chrom, row.loc[~bad, "bin_id"].tolist())
            nan_info.update({
                "in_analysis_sets": in_sets,
                "hg38_N_fraction_nonfinite_bins": n_bad,
                "hg38_N_fraction_clean_bins": n_ok,
                "verdict": ("assembly-gap (expected; safe to drop)"
                            if (n_bad == n_bad and n_bad > 0.5)
                            else "NOT a gap -- non-finite over REAL sequence; "
                                 "this is an extraction bug, investigate"),
            })
            print(f"  !! {int(bad.sum())} bins with non-finite embeddings")
            print(f"     landing in: " + ", ".join(f"{k}={v}"
                                                   for k, v in in_sets.items()))
            print(f"     hg38 N-fraction  non-finite bins: {n_bad:.4f}   "
                  f"clean bins: {n_ok:.4f}")
            print(f"     verdict: {nan_info['verdict']}")
            print(f"     -> dropping these {int(bad.sum())} bins")
            keep_finite = ~bad
            X = X[keep_finite]
            row = row.loc[keep_finite].reset_index(drop=True)
            starts = row["start"].values
            blocks = assign_blocks(starts, N_BLOCKS)
            m_keep, m_ra = m_keep[keep_finite], m_ra[keep_finite]
            m_la, m_neg = m_la[keep_finite], m_neg[keep_finite]
            y = y[keep_finite]

        folds = fold_specs(N_BLOCKS, CV_TEST_BLOCKS, CV_N_FOLDS, RANDOM_STATE)
        res = {"published": [], "ra_vs_neg": [], "la_vs_neg": [],
               "ra_vs_la": [], "mean_score": []}

        for fi, (tr_b, te_b) in enumerate(folds):
            tr = np.isin(blocks, list(tr_b)) & m_keep
            te = np.isin(blocks, list(te_b))
            if len(np.unique(y[tr])) < 2:
                continue

            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=C, max_iter=2000,
                                     class_weight=CLASS_WEIGHT,
                                     random_state=RANDOM_STATE, solver="lbfgs")
            clf.fit(sc.transform(X[tr]), y[tr])

            def score(mask):
                if mask.sum() == 0:
                    return np.array([])
                return clf.predict_proba(sc.transform(X[mask]))[:, 1]

            # 1. reproduce the published held-out AUROC
            te_keep = te & m_keep
            s_pub = score(te_keep)
            a_pub = roc_auc_score(y[te_keep], s_pub)
            res["published"].append(a_pub)

            # 2/3/4. held-out cardiac biosamples, test blocks only
            te_ra, te_la, te_neg = te & m_ra, te & m_la, te & m_neg
            s_ra, s_la, s_neg = score(te_ra), score(te_la), score(te_neg)

            def auc(sp, sn):
                if len(sp) < 5 or len(sn) < 5:
                    return float("nan")
                yy = np.r_[np.ones(len(sp), int), np.zeros(len(sn), int)]
                return roc_auc_score(yy, np.r_[sp, sn])

            a_ra = auc(s_ra, s_neg)     # adult cardiac vs fetal non-cardiac
            a_la = auc(s_la, s_neg)     # fetal cardiac vs fetal non-cardiac
            a_rl = auc(s_ra, s_la)      # adult cardiac vs FETAL CARDIAC  <-- key
            res["ra_vs_neg"].append(a_ra)
            res["la_vs_neg"].append(a_la)
            res["ra_vs_la"].append(a_rl)
            res["mean_score"].append(
                {"RA_adult": float(np.mean(s_ra)) if len(s_ra) else None,
                 "LA_fetal": float(np.mean(s_la)) if len(s_la) else None,
                 "noncardiac_fetal": float(np.mean(s_neg)) if len(s_neg) else None,
                 "n_ra": int(len(s_ra)), "n_la": int(len(s_la)),
                 "n_neg": int(len(s_neg))})
            print(f"  fold {fi}: published={a_pub:.4f} | RA(adult) vs neg="
                  f"{a_ra:.4f} | LA(fetal) vs neg={a_la:.4f} | "
                  f"RA vs LA={a_rl:.4f}")

        def ms(k):
            v = np.array([x for x in res[k] if not np.isnan(x)])
            return (float(v.mean()), float(v.std())) if v.size else (float("nan"),) * 2

        print(f"\n  {'-'*60}")
        for k, lbl in [("published", "published probe (cardiac vs noncardiac)"),
                       ("ra_vs_neg", "held-out ADULT cardiac (RA) vs fetal negs"),
                       ("la_vs_neg", "held-out FETAL cardiac (LA) vs fetal negs"),
                       ("ra_vs_la", "ADULT cardiac vs FETAL cardiac  [KEY]")]:
            m, s = ms(k)
            print(f"  {lbl:<46s} {m:.4f} +/- {s:.4f}")

        report[chrom] = {
            "nonfinite": nan_info,
            "n_ra_bins": int(m_ra.sum()), "n_la_bins": int(m_la.sum()),
            "n_neg_bins": int(m_neg.sum()),
            "published_mean": ms("published")[0], "published_sd": ms("published")[1],
            "ra_vs_neg_mean": ms("ra_vs_neg")[0], "ra_vs_neg_sd": ms("ra_vs_neg")[1],
            "la_vs_neg_mean": ms("la_vs_neg")[0], "la_vs_neg_sd": ms("la_vs_neg")[1],
            "ra_vs_la_mean": ms("ra_vs_la")[0], "ra_vs_la_sd": ms("ra_vs_la")[1],
            "per_fold": {k: res[k] for k in
                         ["published", "ra_vs_neg", "la_vs_neg", "ra_vs_la"]},
            "mean_scores_per_fold": res["mean_score"],
        }
        del X
        # checkpoint after every chromosome so a crash late in a 22-chrom run
        # never costs the chromosomes already done
        (out_dir / "task1f_stage_vs_tissue.json").write_text(
            json.dumps(report, indent=2))

      except Exception as exc:                                    # noqa: BLE001
        print(f"  !! {chrom} FAILED: {type(exc).__name__}: {exc}", flush=True)
        report[chrom] = {"error": f"{type(exc).__name__}: {exc}"}
        (out_dir / "task1f_stage_vs_tissue.json").write_text(
            json.dumps(report, indent=2))

    (out_dir / "task1f_stage_vs_tissue.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_dir/'task1f_stage_vs_tissue.json'}")

    print(f"\n{'='*78}\nINTERPRETATION\n{'='*78}")
    print("  cardiac-identity probe -> RA vs LA ~ 0.5, and LA vs neg ~ RA vs neg")
    print("  stage probe            -> RA vs LA >> 0.5, and LA vs neg ~ 0.5 or below")
    print(f"\n  {'chrom':>7s} {'published':>10s} {'RA-vs-neg':>10s} "
          f"{'LA-vs-neg':>10s} {'RA-vs-LA':>10s} {'nonfinite':>10s}")
    ok = {c: r for c, r in report.items() if "error" not in r}
    for c, r in ok.items():
        print(f"  {c:>7s} {r['published_mean']:10.3f} {r['ra_vs_neg_mean']:10.3f} "
              f"{r['la_vs_neg_mean']:10.3f} {r['ra_vs_la_mean']:10.3f} "
              f"{r['nonfinite']['n_nonfinite_bins']:10d}")
    for c, r in report.items():
        if "error" in r:
            print(f"  {c:>7s}  FAILED: {r['error']}")

    if ok:
        print(f"\n  --- across {len(ok)} chromosomes (mean +/- SD, "
              f"and 95% CI of the mean) ---")
        for k, lbl in [("published_mean", "published probe"),
                       ("ra_vs_neg_mean", "held-out ADULT cardiac vs fetal negs"),
                       ("la_vs_neg_mean", "held-out FETAL cardiac vs fetal negs"),
                       ("ra_vs_la_mean", "ADULT vs FETAL cardiac  [stage effect]")]:
            v = np.array([r[k] for r in ok.values()])
            v = v[np.isfinite(v)]
            se = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else float("nan")
            print(f"  {lbl:<40s} {v.mean():.4f} +/- {v.std(ddof=1):.4f}   "
                  f"95% CI [{v.mean() - 1.96 * se:.4f}, {v.mean() + 1.96 * se:.4f}]")
        print("\n  A pure tissue probe requires ADULT-vs-FETAL-cardiac = 0.5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
