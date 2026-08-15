#!/usr/bin/env python
"""Run the probe on the 2x2 (tissue x stage), and test the Task 1 prediction.

CONTRASTS (identical coordinate-blocked CV harness to the published probe):
  A  adult cardiac vs adult non-cardiac   STAGE-MATCHED -- the clean claim
  B  adult cardiac vs fetal non-cardiac   the PUBLISHED, confounded contrast
  C  fetal cardiac vs fetal non-cardiac   stage-matched, fetal side
  D  fetal cardiac vs adult non-cardiac   reverse cross

READING IT
  A ~= B      -> the confound inflated nothing; the published number stands.
  A << B      -> the published number was inflated by developmental stage. A is
                 the honest effect size.
  A ~= C      -> the cardiac signal is stage-independent (good: it is a tissue
                 signal).
  A >> 0.5    -> tissue identity is recoverable with stage held constant.

THE FALSIFIABLE KIDNEY TEST (--heads). Task 1 concluded that AG's kidney head
(#262, ADULT) looked inverted only because it was scored against a FETAL kidney
label. The new adult kidney sample (ENCSR604VIY) is the SAME CURIE as head #262.
So with an adult kidney label the head MUST behave normally:
    - self-identification: near the top of the 305 tracks (was 288th)
    - vs a cardiac-positive label: BELOW 0.5, like every other matched head
If it does not, the Task 1 explanation is wrong. Requires the DNase predict
tensors, which exist only for chr1/chr11/chr22.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
META = DATA_ROOT / "track_metadata" / "track_metadata_dnase.json"

N_BLOCKS, CV_TEST_BLOCKS, CV_N_FOLDS = 10, 2, 5
C, CLASS_WEIGHT, RANDOM_STATE = 1.0, "balanced", 42

CONTRASTS = {"A": "adult cardiac vs ADULT non-cardiac  [stage-matched]",
             "B": "adult cardiac vs fetal non-cardiac  [PUBLISHED]",
             "C": "fetal cardiac vs fetal non-cardiac  [stage-matched]",
             "D": "fetal cardiac vs ADULT non-cardiac  [reverse cross]"}


def assign_blocks(starts):
    edges = np.linspace(starts.min(), starts.max() + 1, N_BLOCKS + 1)
    return np.clip(np.searchsorted(edges, starts, side="right") - 1,
                   0, N_BLOCKS - 1).astype(np.int32)


def folds():
    rng = np.random.default_rng(RANDOM_STATE)
    out = []
    for _ in range(CV_N_FOLDS):
        te = set(rng.choice(np.arange(N_BLOCKS), CV_TEST_BLOCKS,
                            replace=False).tolist())
        out.append((set(range(N_BLOCKS)) - te, te))
    return out


def load_emb(chrom, wanted):
    pf = pq.ParquetFile(
        DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet")
    rows, ids = [], []
    for b in pf.iter_batches(batch_size=50_000, columns=["bin_id", "embedding"]):
        d = b.to_pydict()
        for bid, e in zip(d["bin_id"], d["embedding"]):
            if bid in wanted:
                rows.append(np.asarray(e, dtype=np.float32))
                ids.append(bid)
    return np.stack(rows), ids


def auroc_ranks(r, y):
    p = int(y.sum()); n = int(y.size - p)
    if p == 0 or n == 0:
        return float("nan")
    return (float(r[y == 1].sum()) - p * (p + 1) / 2.0) / (p * n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+",
                    default=[f"chr{i}" for i in range(1, 23)])
    ap.add_argument("--panel", default="five", choices=["five", "strict3"])
    ap.add_argument("--heads", action="store_true",
                    help="also run the kidney-head test (chr1/chr11/chr22 only)")
    ap.add_argument("--out", default="revision/results/task0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {}

    for chrom in a.chroms:
      try:
        print(f"\n{'='*80}\n{chrom}  (panel={a.panel})\n{'='*80}", flush=True)
        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")

        need = np.zeros(len(lab), bool)
        for c in CONTRASTS:
            need |= lab[f"{c}_pos_{a.panel}"].values
            need |= lab[f"{c}_neg_{a.panel}"].values
        wanted = set(lab.loc[need, "bin_id"])
        print(f"  loading {len(wanted)} embeddings...")
        X, ids = load_emb(chrom, wanted)
        pos_of = {b: i for i, b in enumerate(ids)}
        row = lab.loc[need].reset_index(drop=True)
        X = X[np.array([pos_of[b] for b in row["bin_id"]])]

        fin = np.isfinite(X).all(axis=1)
        if not fin.all():
            print(f"  dropped {int((~fin).sum())} non-finite bins")
            X, row = X[fin], row.loc[fin].reset_index(drop=True)
        blocks = assign_blocks(row["start"].values)

        res = {}
        for c, desc in CONTRASTS.items():
            pos = row[f"{c}_pos_{a.panel}"].values
            neg = row[f"{c}_neg_{a.panel}"].values
            m = pos | neg
            y = pos.astype(int)
            if pos.sum() < 50 or neg.sum() < 50:
                print(f"  {c}: too few bins (pos={pos.sum()}, neg={neg.sum()})")
                res[c] = {"auroc_mean": float("nan"), "n_pos": int(pos.sum()),
                          "n_neg": int(neg.sum())}
                continue
            aus = []
            for tr_b, te_b in folds():
                tr = np.isin(blocks, list(tr_b)) & m
                te = np.isin(blocks, list(te_b)) & m
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                    continue
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(C=C, max_iter=2000,
                                         class_weight=CLASS_WEIGHT,
                                         random_state=RANDOM_STATE,
                                         solver="lbfgs")
                clf.fit(sc.transform(X[tr]), y[tr])
                s = clf.predict_proba(sc.transform(X[te]))[:, 1]
                aus.append(roc_auc_score(y[te], s))
            aus = np.array(aus)
            res[c] = {"auroc_mean": float(aus.mean()),
                      "auroc_sd": float(aus.std()),
                      "per_fold": [float(v) for v in aus],
                      "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
            print(f"  {c}  {desc:<48s} AUROC {aus.mean():.4f} +/- {aus.std():.4f}"
                  f"   (pos={pos.sum()}, neg={neg.sum()})")

        report[chrom] = {"panel": a.panel, "contrasts": res}

        # ---- the falsifiable kidney-head test ---------------------------
        pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
        if a.heads and pp.exists():
            print(f"\n  --- kidney-head test (AG head #262 is ADULT) ---")
            meta = {int(e["track_index"]): e for e in json.loads(META.read_text())}
            tab = pq.read_table(pp, columns=["bin_id", "dnase_tracks"])
            bids = tab.column("bin_id").to_pylist()
            T = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
                zero_copy_only=False).astype(np.float32).reshape(len(bids), -1)[:, :305]
            o = pd.DataFrame({"bin_id": bids, "r": np.arange(len(bids))})
            L = lab.merge(o, on="bin_id", how="inner")
            T = T[L["r"].values]

            hk = {}
            for lbl, col in [("fetal kidney (published)", "kidney_in_peak"),
                             ("ADULT kidney (new)", "kidney_adult_in_peak")]:
                yk = L[col].values.astype(int)
                sc_ = np.array([auroc_ranks(rankdata(T[:, j]), yk)
                                for j in range(305)])
                rank262 = int((sc_ > sc_[262]).sum()) + 1
                best = int(np.nanargmax(sc_))
                hk[lbl] = {"auroc_at_262": float(sc_[262]),
                           "rank_of_262": rank262,
                           "best_track": best,
                           "best_name": meta[best]["biosample_name"],
                           "auroc_at_best": float(sc_[best])}
                print(f"    self-ID vs {lbl:<26s}: head262 AUROC="
                      f"{sc_[262]:.3f}  rank={rank262:3d}/305  "
                      f"(best={best} {meta[best]['biosample_name'][:22]} "
                      f"{sc_[best]:.3f})")

            # head 262 vs a cardiac-positive label, both panels' A and B
            for c in ["A", "B"]:
                pos = L[f"{c}_pos_{a.panel}"].values
                neg = L[f"{c}_neg_{a.panel}"].values
                m = pos | neg
                if m.sum() < 100:
                    continue
                y = pos[m].astype(int)
                v = auroc_ranks(rankdata(T[m, 262]), y)
                hk[f"head262_vs_contrast_{c}"] = float(v)
                flag = ("  <- BELOW 0.5, behaves normally"
                        if v < 0.5 else "  <- STILL ABOVE 0.5")
                print(f"    head262 AUROC vs contrast {c} "
                      f"({CONTRASTS[c][:34]}): {v:.4f}{flag}")
            report[chrom]["kidney_head_test"] = hk
            del T
        del X

        (out / f"task0d_probe_2x2_{a.panel}.json").write_text(
            json.dumps(report, indent=2))
      except Exception as exc:                                    # noqa: BLE001
        print(f"  !! {chrom} FAILED: {type(exc).__name__}: {exc}", flush=True)
        report[chrom] = {"error": f"{type(exc).__name__}: {exc}"}

    # ---- summary --------------------------------------------------------
    ok = {c: r for c, r in report.items() if "error" not in r}
    print(f"\n{'='*80}\nSUMMARY (panel={a.panel}, {len(ok)} chromosomes)\n{'='*80}")
    print(f"  {'chrom':>7s} " + " ".join(f"{c:>9s}" for c in CONTRASTS))
    for c, r in ok.items():
        print(f"  {c:>7s} " + " ".join(
            f"{r['contrasts'][k]['auroc_mean']:9.3f}" for k in CONTRASTS))
    if ok:
        print(f"\n  {'contrast':<50s} {'mean':>7s} {'SD':>7s}  95% CI")
        for k, desc in CONTRASTS.items():
            v = np.array([r["contrasts"][k]["auroc_mean"] for r in ok.values()])
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            se = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else float("nan")
            print(f"  {k}: {desc:<47s} {v.mean():7.4f} {v.std(ddof=1):7.4f}  "
                  f"[{v.mean()-1.96*se:.4f}, {v.mean()+1.96*se:.4f}]")
        vA = np.array([r["contrasts"]["A"]["auroc_mean"] for r in ok.values()])
        vB = np.array([r["contrasts"]["B"]["auroc_mean"] for r in ok.values()])
        d = vB - vA
        d = d[np.isfinite(d)]
        if d.size:
            se = d.std(ddof=1) / np.sqrt(d.size)
            print(f"\n  INFLATION FROM THE CONFOUND  (B - A) = {d.mean():+.4f} "
                  f"+/- {d.std(ddof=1):.4f}  "
                  f"95% CI [{d.mean()-1.96*se:+.4f}, {d.mean()+1.96*se:+.4f}]")
            print("  (B is the published contrast; A holds developmental stage "
                  "constant.)")
    print(f"\nwrote {out}/task0d_probe_2x2_{a.panel}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
