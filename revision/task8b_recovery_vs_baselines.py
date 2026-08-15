#!/usr/bin/env python
"""Task 8b — held-out-biosample RECOVERY vs baselines, matched CV.

Task 8 showed (on ~comparable bins) that the manuscript's "decisive" held-out
recovery (Phase E.2, de-novo embedding probe at 0.93-0.98) barely beats a single
generic-openness feature (mean of AG's 305 DNase heads, ~0.94-0.96). This locks
that comparison on IDENTICAL bins and coordinate-blocked CV folds.

For each held-out biosample, four models on the SAME bins/CV:
  (a) embedding            3072-d          -- the manuscript's E.2
  (b) mean_dnase           1 feature       -- pan-tissue openness floor
  (c) all 305 DNase tracks 305 features    -- AG's OWN full output. If this
                                              recovers the biosample as well as the
                                              embedding, the biosample is fully in
                                              AG's output distribution (Reviewer 2).
  (d) GC + CpG o/e         3 features      -- sequence-composition floor

Negatives subsampled to neg_multiple x n_pos (fixed seed) to keep it tractable;
AUROC is prevalence-robust so this does not bias the comparison.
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
HOLDOUTS = ["cardiac_myoblast", "substantia_nigra", "nci_h510a"]
N_BLOCKS, CV_TEST_BLOCKS, CV_N_FOLDS = 10, 2, 5
C, CLASS_WEIGHT, SEED = 1.0, "balanced", 42
BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


def assign_blocks(starts):
    edges = np.linspace(starts.min(), starts.max() + 1, N_BLOCKS + 1)
    return np.clip(np.searchsorted(edges, starts, side="right") - 1,
                   0, N_BLOCKS - 1).astype(np.int32)


def cv_folds():
    rng = np.random.default_rng(SEED)
    return [(set(range(N_BLOCKS)) - te, te) for te in
            [set(rng.choice(np.arange(N_BLOCKS), CV_TEST_BLOCKS,
                            replace=False).tolist()) for _ in range(CV_N_FOLDS)]]


def cv_auroc(X, y, blocks):
    aus = []
    for tr_b, te_b in cv_folds():
        tr = np.isin(blocks, list(tr_b)); te = np.isin(blocks, list(te_b))
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000, class_weight=CLASS_WEIGHT,
                                 random_state=SEED, solver="lbfgs")
        clf.fit(sc.transform(X[tr]), y[tr])
        s = clf.predict_proba(sc.transform(X[te]))[:, 1]
        aus.append(roc_auc_score(y[te], s))
    return (float(np.mean(aus)), float(np.std(aus))) if aus else (float("nan"),) * 2


def gc_cpg(fa, chrom, starts, half=1024):
    Lc = len(fa[chrom])
    out = np.zeros((len(starts), 3), np.float32)
    for i, s in enumerate(starts):
        c = int(s) + 64
        seq = fa[chrom][max(0, c - half):min(Lc, c + half)]
        a = np.frombuffer(seq.encode(), "S1"); n = max(len(a), 1)
        g = (a == b"G").sum(); cc = (a == b"C").sum()
        cg = ((a[:-1] == b"C") & (a[1:] == b"G")).sum()
        exp = cc * g / n if n else 0
        out[i] = [(g + cc) / n, cg / exp if exp > 0 else 0.0, cc / n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--neg-multiple", type=int, default=5)
    ap.add_argument("--out", default="revision/results/task8")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from pyfaidx import Fasta
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    rep = {}

    for bio in HOLDOUTS:
        rep[bio] = {}
        for chrom in a.chroms:
            hp = DATA_ROOT / chrom / "labels" / f"{chrom}_{bio}_holdout_labels.parquet"
            pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
            ep = DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet"
            if not (hp.exists() and pp.exists()):
                continue
            print(f"\n{'='*68}\n{bio}  {chrom}\n{'='*68}", flush=True)
            hd = pd.read_parquet(hp)
            peak = hd[f"{bio}_peak"].values.astype(bool)
            n_pos = int(peak.sum())
            rng = np.random.default_rng(SEED)
            neg_idx = np.flatnonzero(~peak)
            keep_neg = rng.choice(neg_idx,
                                  min(len(neg_idx), a.neg_multiple * n_pos),
                                  replace=False)
            sel = np.concatenate([np.flatnonzero(peak), keep_neg])
            sel.sort()
            sub = hd.iloc[sel].reset_index(drop=True)
            y = sub[f"{bio}_peak"].values.astype(int)
            starts = sub["start"].values
            blocks = assign_blocks(starts)
            want = set(sub["bin_id"])
            print(f"  n_pos={n_pos}  n_neg={len(keep_neg)}  total={len(sub)}",
                  flush=True)

            # gather each source into a bin_id -> vector dict, then align on the
            # intersection in sub order (robust; no positional reindexing).
            tab = pq.read_table(pp, columns=["bin_id", "dnase_tracks"])
            bids = tab.column("bin_id").to_pylist()
            Tall = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
                zero_copy_only=False).astype(np.float32).reshape(len(bids), -1)[:, :305]
            dnase_by_id = {b: Tall[i] for i, b in enumerate(bids) if b in want}
            del Tall

            pf = pq.ParquetFile(ep); emb_by_id = {}
            for b in pf.iter_batches(batch_size=50_000,
                                     columns=["bin_id", "embedding"]):
                d = b.to_pydict()
                for bid, e in zip(d["bin_id"], d["embedding"]):
                    if bid in want:
                        emb_by_id[bid] = np.asarray(e, np.float32)

            G_all = gc_cpg(fa, chrom, starts)   # aligned to sub rows already

            keep = np.array([bid in dnase_by_id and bid in emb_by_id
                             for bid in sub["bin_id"]])
            ids = sub["bin_id"].values[keep]
            Tb = np.stack([dnase_by_id[b] for b in ids])
            Eb = np.stack([emb_by_id[b] for b in ids])
            mdb = Tb.mean(axis=1, keepdims=True)
            Gb = G_all[keep]
            yb = y[keep]; bb = blocks[keep]

            res = {}
            for tag, X in [("embedding", Eb), ("mean_dnase", mdb),
                           ("dnase_305", Tb), ("gc_cpg", Gb)]:
                mu, sd = cv_auroc(X, yb, bb)
                res[tag] = {"auroc": mu, "sd": sd, "n_features": X.shape[1]}
                print(f"  {tag:<12s} ({X.shape[1]:>4d} feat)  AUROC {mu:.4f} +/- {sd:.4f}")
            res["embedding_minus_meandnase"] = (
                res["embedding"]["auroc"] - res["mean_dnase"]["auroc"])
            res["embedding_minus_dnase305"] = (
                res["embedding"]["auroc"] - res["dnase_305"]["auroc"])
            res["n_pos"] = n_pos
            print(f"  embedding - mean_dnase = "
                  f"{res['embedding_minus_meandnase']:+.4f}   "
                  f"embedding - 305track = {res['embedding_minus_dnase305']:+.4f}")
            rep[bio][chrom] = res
            del Eb, Tb, dnase_by_id, emb_by_id
            (out / "task8b_recovery_vs_baselines.json").write_text(
                json.dumps(rep, indent=2))

    print(f"\n{'='*68}\nSUMMARY (mean over chromosomes)\n{'='*68}")
    print(f"  {'biosample':>17s} {'embed':>7s} {'meanDNase':>9s} {'305trk':>7s} "
          f"{'GC+CpG':>7s} {'emb-open':>9s}")
    for bio, chr_res in rep.items():
        def m(tag, sub="auroc"):
            v = [r[tag][sub] for r in chr_res.values()] if all(
                tag in r for r in chr_res.values()) else []
            return np.mean(v) if v else float("nan")
        eo = np.mean([r["embedding_minus_meandnase"] for r in chr_res.values()])
        print(f"  {bio:>17s} {m('embedding'):7.3f} {m('mean_dnase'):9.3f} "
              f"{m('dnase_305'):7.3f} {m('gc_cpg'):7.3f} {eo:+9.3f}")
    print("\n  emb-open small -> 'recovery' is generic accessibility, not")
    print("                    biosample-specific embedding signal.")
    print("  305track ~ embed -> the biosample is in AG's own output distribution.")
    print(f"\nwrote {out}/task8b_recovery_vs_baselines.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
