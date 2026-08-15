#!/usr/bin/env python
"""Task 6b — from-scratch CNN on ~2 kb one-hot sequence.

Completes Task 6. The k-mer LR (task6a) already recovers most of the published
AUROC from local composition; a CNN can capture motif-level features k-mers miss,
so it can only NARROW the embedding's margin further. Running it forecloses the
reviewer counter "a CNN would have done better", and gives the strongest fair
short-context baseline.

Identical bins / labels / coordinate-blocked CV as the embedding probe and the
k-mer baseline. ~2 kb window (+/-1024 bp) of one-hot, matching the k-mer window.
Contrasts A (stage-matched) and B (published), chr1/chr11/chr22. GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
GENOME_FA = "/mnt/local_data/data/deepmind/genome_embedding/hg38.fa"
N_BLOCKS, CV_TEST_BLOCKS, CV_N_FOLDS = 10, 2, 5
SEED = 42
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


def build_onehots(fa, chrom, starts, half):
    Lc = len(fa[chrom])
    out = np.zeros((len(starts), 2 * half, 4), np.uint8)
    for i, s in enumerate(starts):
        c = int(s) + 64
        lo, hi = max(0, c - half), min(Lc, c + half)
        seq = fa[chrom][lo:hi]
        oh = np.zeros((2 * half, 4), np.uint8)
        a = np.frombuffer(seq.encode(), dtype="S1")
        for b, v in BASE.items():
            oh[: len(a), v] = (a == b.encode())
        out[i] = oh
    return out


def make_model():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv1d(4, 64, 11, padding=5), nn.BatchNorm1d(64), nn.ReLU(),
        nn.MaxPool1d(4),
        nn.Conv1d(64, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
        nn.MaxPool1d(4),
        nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
        nn.AdaptiveMaxPool1d(1), nn.Flatten(),
        nn.Dropout(0.3), nn.Linear(96, 1),
    )


def train_eval_fold(Xtr, ytr, Xte, yte, device, epochs, bs, lr):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(SEED)
    model = make_model().to(device)
    pos_w = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)],
                         dtype=torch.float32, device=device)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # (N, L, 4) uint8 -> (N, 4, L) float on the fly
    tr = TensorDataset(torch.from_numpy(Xtr),
                       torch.from_numpy(ytr.astype(np.float32)))
    dl = DataLoader(tr, batch_size=bs, shuffle=True, drop_last=False)
    model.train()
    for ep in range(epochs):
        for xb, yb in dl:
            xb = xb.permute(0, 2, 1).float().to(device)
            yb = yb.to(device)
            opt.zero_grad()
            out = model(xb).squeeze(1)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()

    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(Xte), 1024):
            xb = torch.from_numpy(Xte[i:i + 1024]).permute(0, 2, 1).float().to(device)
            scores.append(torch.sigmoid(model(xb).squeeze(1)).cpu().numpy())
    s = np.concatenate(scores)
    return roc_auc_score(yte, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr1", "chr11", "chr22"])
    ap.add_argument("--contrasts", nargs="+", default=["A", "B"])
    ap.add_argument("--panel", default="five")
    ap.add_argument("--half", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="revision/results/task6")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from pyfaidx import Fasta
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)

    # pull the k-mer/embedding reference from task6a if present
    ref = {}
    ref_path = out / "task6a_sequence_baseline.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())

    rep = {}
    for chrom in a.chroms:
        for contrast in a.contrasts:
            key = f"{chrom}_{contrast}"
            print(f"\n{'='*72}\n{key}  CNN (+/-{a.half}bp, {a.epochs} epochs)\n"
                  f"{'='*72}", flush=True)
            lab = pd.read_parquet(
                DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
            pos = lab[f"{contrast}_pos_{a.panel}"].values
            neg = lab[f"{contrast}_neg_{a.panel}"].values
            m = pos | neg
            sub = lab.loc[m].reset_index(drop=True)
            y = sub[f"{contrast}_pos_{a.panel}"].values.astype(int)
            starts = sub["start"].values
            blocks = assign_blocks(starts)
            print(f"  {len(y)} bins  building one-hot...", flush=True)
            X = build_onehots(fa, chrom, starts, a.half)

            aus = []
            for fi, (tr_b, te_b) in enumerate(cv_folds()):
                tr = np.isin(blocks, list(tr_b)); te = np.isin(blocks, list(te_b))
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                    continue
                au = train_eval_fold(X[tr], y[tr], X[te], y[te],
                                     a.device, a.epochs, a.batch_size, a.lr)
                aus.append(au)
                print(f"    fold {fi}: AUROC {au:.4f}", flush=True)
            aus = np.array(aus)
            r = {"cnn_auroc": float(aus.mean()), "cnn_sd": float(aus.std()),
                 "per_fold": [float(v) for v in aus], "n": int(len(y))}
            if key in ref:
                r["embedding"] = ref[key]["embedding"]["auroc"]
                r["best_kmer"] = max(ref[key]["kmer"][k]["auroc"]
                                     for k in ref[key]["kmer"])
                r["gc_cpg"] = ref[key]["gc_cpg"]["auroc"]
            rep[key] = r
            print(f"\n  CNN AUROC = {aus.mean():.4f} +/- {aus.std():.4f}")
            if "embedding" in r:
                print(f"  (embedding {r['embedding']:.4f}, best k-mer "
                      f"{r['best_kmer']:.4f}, GC+CpG {r['gc_cpg']:.4f})")
                print(f"  embedding - CNN = {r['embedding'] - aus.mean():+.4f}")
            del X
            (out / "task6b_cnn_baseline.json").write_text(json.dumps(rep, indent=2))

    print(f"\n{'='*72}\nSUMMARY\n{'='*72}")
    print(f"  {'key':>10s} {'embedding':>10s} {'GC+CpG':>8s} {'k-mer':>8s} "
          f"{'CNN':>8s} {'emb-CNN':>8s}")
    for key, r in rep.items():
        if "embedding" in r:
            print(f"  {key:>10s} {r['embedding']:10.4f} {r['gc_cpg']:8.4f} "
                  f"{r['best_kmer']:8.4f} {r['cnn_auroc']:8.4f} "
                  f"{r['embedding'] - r['cnn_auroc']:+8.4f}")
        else:
            print(f"  {key:>10s} {'':10s} {'':8s} {'':8s} {r['cnn_auroc']:8.4f}")
    print("\n  CNN is the strongest fair short-context baseline. emb - CNN is the")
    print("  cleanest measure of what the 1 Mb context adds beyond local sequence.")
    print(f"\nwrote {out}/task6b_cnn_baseline.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
