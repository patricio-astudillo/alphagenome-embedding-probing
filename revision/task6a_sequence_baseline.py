#!/usr/bin/env python
"""Task 6a — short-context / sequence-composition baselines.

Reviewer 2 wants evidence AlphaGenome's 1 Mb context does anything for this task.
Independently: without a from-sequence baseline we do not know what an AUROC of
0.89 MEANS. If GC content or a k-mer logistic regression on ~2 kb of local sequence
already reaches 0.85, the embedding is demonstrating far less than the paper claims.

Baselines, all on the IDENTICAL bins, labels and coordinate-blocked CV harness as
the embedding probe:
  * GC fraction + CpG observed/expected  (2-3 features)
  * k-mer frequency logistic regression, sweep k in {2..6}, on a window of local
    sequence around the bin (default +/-1 kb)
The embedding probe is refit on the SAME bins in the same run, so the comparison is
apples-to-apples in one table.

(The from-scratch CNN is task6b; this file is the fast, decisive one.)

Contrast A = stage-matched (the honest task). Contrast B = published.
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


def seq_to_int(seq):
    a = np.full(len(seq), -1, np.int8)
    for b, v in BASE.items():
        a[np.frombuffer(seq.encode(), dtype="S1") == b.encode()] = v
    return a


def gc_cpg_features(seq_int):
    """[GC fraction, CpG obs/exp] over the window."""
    valid = seq_int >= 0
    n = max(valid.sum(), 1)
    gc = np.isin(seq_int, [1, 2]).sum() / n
    g = (seq_int == 2).sum(); c = (seq_int == 1).sum()
    cg = ((seq_int[:-1] == 1) & (seq_int[1:] == 2)).sum()   # CpG dinucleotide
    exp = (c * g) / n if n else 0
    cpg_oe = cg / exp if exp > 0 else 0.0
    return [gc, cpg_oe, c / n]


def kmer_freq(seq_int, k, n_kmers):
    L = len(seq_int)
    if L < k:
        return np.zeros(n_kmers, np.float32)
    powers = (4 ** np.arange(k - 1, -1, -1)).astype(np.int64)
    codes = np.zeros(L - k + 1, np.int64)
    valid = np.ones(L - k + 1, bool)
    for j in range(k):
        b = seq_int[j:L - k + 1 + j]
        codes += b.astype(np.int64) * powers[j]
        valid &= (b >= 0)
    counts = np.bincount(codes[valid], minlength=n_kmers).astype(np.float32)
    s = counts.sum()
    return counts / s if s else counts


def extract(fa, chrom, starts, half):
    """Window sequences centred on each bin, +/-half bp; returns list of int arrays."""
    L = len(fa[chrom])
    out = []
    for s in starts:
        c = int(s) + 64                      # bin centre (bin is 128 bp)
        lo, hi = max(0, c - half), min(L, c + half)
        out.append(seq_to_int(fa[chrom][lo:hi]))
    return out


def load_labels_bins(chrom, contrast, panel):
    lab = pd.read_parquet(
        DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
    pos = lab[f"{contrast}_pos_{panel}"].values
    neg = lab[f"{contrast}_neg_{panel}"].values
    m = pos | neg
    sub = lab.loc[m].reset_index(drop=True)
    return sub, sub[f"{contrast}_pos_{panel}"].values.astype(int)


def load_embeddings(chrom, bin_ids):
    pf = pq.ParquetFile(
        DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet")
    want = set(bin_ids); rows, ids = [], []
    for b in pf.iter_batches(batch_size=50_000, columns=["bin_id", "embedding"]):
        d = b.to_pydict()
        for bid, e in zip(d["bin_id"], d["embedding"]):
            if bid in want:
                rows.append(np.asarray(e, dtype=np.float32)); ids.append(bid)
    order = {b: i for i, b in enumerate(ids)}
    X = np.stack(rows)
    return X, order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr1", "chr11", "chr22"])
    ap.add_argument("--contrasts", nargs="+", default=["A", "B"])
    ap.add_argument("--panel", default="five")
    ap.add_argument("--half", type=int, default=1024,
                    help="half-window in bp for sequence features (default +/-1kb)")
    ap.add_argument("--ks", nargs="+", type=int, default=[2, 3, 4, 5, 6])
    ap.add_argument("--out", default="revision/results/task6")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from pyfaidx import Fasta
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    rep = {}

    for chrom in a.chroms:
        for contrast in a.contrasts:
            print(f"\n{'='*76}\n{chrom}  contrast {contrast} "
                  f"(window +/-{a.half}bp)\n{'='*76}", flush=True)
            sub, y = load_labels_bins(chrom, contrast, a.panel)
            starts = sub["start"].values
            blocks = assign_blocks(starts)
            print(f"  {len(y)} bins (pos={int(y.sum())}, neg={int((y==0).sum())})"
                  f"  extracting sequence...", flush=True)
            seqs = extract(fa, chrom, starts, a.half)

            r = {"n": int(len(y)), "n_pos": int(y.sum())}

            # embedding probe on identical bins (reference)
            Xe, order = load_embeddings(chrom, sub["bin_id"].tolist())
            keep = sub["bin_id"].isin(order).values
            Xe = Xe[np.array([order[b] for b in sub.loc[keep, "bin_id"]])]
            # chr4/chr7 carry a handful of non-finite embedding bins over REAL
            # sequence (see Methods); drop and report rather than impute. The
            # sequence baselines are unaffected, so they keep the full bin set —
            # the embedding row is therefore reported on n minus these bins.
            fin = np.isfinite(Xe).all(axis=1)
            n_bad = int((~fin).sum())
            if n_bad:
                print(f"  dropped {n_bad} non-finite embedding bins "
                      f"(sequence baselines keep all bins)")
                r["n_nonfinite_embedding_bins"] = n_bad
            ykeep, bkeep = y[keep][fin], blocks[keep][fin]
            emb_mu, emb_sd = cv_auroc(Xe[fin], ykeep, bkeep)
            r["embedding"] = {"auroc": emb_mu, "sd": emb_sd}
            print(f"  {'EMBEDDING probe (3072-d)':<34s} AUROC {emb_mu:.4f} "
                  f"+/- {emb_sd:.4f}")
            del Xe

            # GC + CpG
            Xg = np.array([gc_cpg_features(s) for s in seqs], np.float32)
            gc_mu, gc_sd = cv_auroc(Xg, y, blocks)
            r["gc_cpg"] = {"auroc": gc_mu, "sd": gc_sd, "n_features": 3}
            print(f"  {'GC + CpG o/e (3 feat)':<34s} AUROC {gc_mu:.4f} "
                  f"+/- {gc_sd:.4f}")

            # k-mer LR sweep
            r["kmer"] = {}
            for k in a.ks:
                nk = 4 ** k
                Xk = np.array([kmer_freq(s, k, nk) for s in seqs], np.float32)
                km_mu, km_sd = cv_auroc(Xk, y, blocks)
                r["kmer"][f"k{k}"] = {"auroc": km_mu, "sd": km_sd, "n_features": nk}
                print(f"  {f'{k}-mer LR ({nk} feat)':<34s} AUROC {km_mu:.4f} "
                      f"+/- {km_sd:.4f}")

            best_seq = max([r["gc_cpg"]["auroc"]]
                           + [r["kmer"][f"k{k}"]["auroc"] for k in a.ks])
            r["best_sequence_auroc"] = float(best_seq)
            r["embedding_minus_best_sequence"] = float(emb_mu - best_seq)
            print(f"  ---")
            print(f"  best sequence-only AUROC        {best_seq:.4f}")
            print(f"  embedding - best sequence       {emb_mu - best_seq:+.4f}")
            rep[f"{chrom}_{contrast}"] = r
            (out / "task6a_sequence_baseline.json").write_text(
                json.dumps(rep, indent=2))

    print(f"\n{'='*76}\nSUMMARY\n{'='*76}")
    print(f"  {'chrom/contrast':>16s} {'embedding':>10s} {'GC+CpG':>8s} "
          f"{'best k-mer':>11s} {'emb - seq':>10s}")
    for key, r in rep.items():
        bk = max(r["kmer"][k]["auroc"] for k in r["kmer"])
        print(f"  {key:>16s} {r['embedding']['auroc']:10.4f} "
              f"{r['gc_cpg']['auroc']:8.4f} {bk:11.4f} "
              f"{r['embedding_minus_best_sequence']:+10.4f}")
    print("\n  emb - seq large (>0.1) -> the 1 Mb embedding adds real signal beyond")
    print("                            local composition.")
    print("  emb - seq small        -> the reported AUROC is largely explained by")
    print("                            short-context sequence composition; the")
    print("                            embedding is demonstrating far less than")
    print("                            claimed.")
    print(f"\nwrote {out}/task6a_sequence_baseline.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
