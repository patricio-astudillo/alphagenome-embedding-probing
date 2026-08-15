#!/usr/bin/env python
"""Task 4a — feasibility: how much of our data is genuinely UNSEEN by each fold?

WHAT THE BRIEF (and Reviewer 1) ASSUMED, AND WHY IT IS WRONG.
Both say "determine which CHROMOSOMES are held out from which fold". AlphaGenome's
split is not by chromosome. `alphagenome/data/fold_intervals.py` shows it inherits
Borzoi's `sequences_human.bed.gz`: ~55.5k genomic INTERVALS, each tagged fold0..7.
Held-out sequence is scattered across every chromosome.

That is better for us: seen and unseen bins are interleaved on the SAME chromosome,
so a seen-vs-unseen comparison controls for chromosome identity automatically.

Model version -> data folds (from fold_intervals.py):
    FOLD_0 : valid=fold0, test=fold1, train = the other six
    FOLD_1 : valid=fold3, test=fold4, train = the other six
    FOLD_2 : valid=fold2, test=fold5, train = the other six
    FOLD_3 : valid=fold6, test=fold7, train = the other six
    ALL_FOLDS: train = ALL EIGHT  <-- so the published embeddings are in-sample
                                      for every bin. The reviewers are right.

THE SUBTLETY THAT MATTERS. The intervals OVERLAP -- 55,497 x ~197 kb = 10.9 Gb over
a 3.1 Gb genome, ~3.5x coverage. So one bin can lie inside intervals belonging to
several different folds. A bin is genuinely unseen by model k ONLY IF no interval
from any of k's six TRAINING folds covers it. Assigning each bin a single fold
(e.g. by nearest interval start) silently overstates the unseen set.

This script computes, per chromosome and per fold model:
    n_seen    : covered by >=1 train-fold interval        (in-sample sequence)
    n_unseen  : covered by NO train-fold interval         (out-of-sample sequence)
    n_test    : unseen AND inside the model's TEST fold   (the clean test set)
and the class balance within each, since a probe needs both classes.

If n_unseen is large enough to train/evaluate on, Task 4 is runnable. If it is
tiny, the experiment cannot be done this way and we say so.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib.bed_utils import overlaps_any_fast  # noqa: E402

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
BORZOI = ("https://github.com/calico/borzoi/raw/"
          "5c9358222b5026abb733ed5fb84f3f6c77239b37/data/sequences_human.bed.gz")

# from alphagenome/data/fold_intervals.py
VALID = {0: "fold0", 1: "fold3", 2: "fold2", 3: "fold6"}
TEST = {0: "fold1", 1: "fold4", 2: "fold5", 3: "fold7"}
ALL = [f"fold{i}" for i in range(8)]


def train_folds(k: int) -> list[str]:
    return [f for f in ALL if f not in (VALID[k], TEST[k])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+",
                    default=[f"chr{i}" for i in range(1, 23)])
    ap.add_argument("--panel", default="five")
    ap.add_argument("--out", default="revision/results/task4")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print("loading Borzoi fold intervals...")
    b = pd.read_csv(BORZOI, sep="\t", names=["chrom", "start", "end", "fold"])
    print(f"  {len(b)} intervals, mean length {int((b.end - b.start).mean())} bp")
    print(f"  total span {(b.end - b.start).sum() / 1e9:.2f} Gb over a 3.1 Gb "
          f"genome -> ~{(b.end - b.start).sum() / 3.1e9:.1f}x coverage "
          f"(intervals OVERLAP)")

    rep = {}
    for chrom in a.chroms:
        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
        # contrast A = the clean stage-matched task from Task 0
        pos = lab[f"A_pos_{a.panel}"].values
        neg = lab[f"A_neg_{a.panel}"].values
        m = pos | neg
        bs = lab.loc[m, "start"].values.astype(np.int64)
        be = lab.loc[m, "end"].values.astype(np.int64)
        y = pos[m].astype(int)

        sub = b[b.chrom == chrom]
        cov = {}
        for f in ALL:
            iv = sub.loc[sub.fold == f, ["start", "end"]].values.astype(np.int64)
            iv = iv[np.argsort(iv[:, 0])]
            cov[f] = overlaps_any_fast(bs, be, iv)

        print(f"\n{chrom}: {m.sum()} discriminative bins "
              f"(pos={int(y.sum())}, neg={int((y == 0).sum())})")
        r = {"n_bins": int(m.sum()), "n_pos": int(y.sum()),
             "n_neg": int((y == 0).sum()), "folds": {}}
        print(f"  {'model':>8s} {'seen':>9s} {'UNSEEN':>9s} {'%unseen':>8s} "
              f"{'unseen pos':>10s} {'unseen neg':>10s} {'in TEST fold':>13s}")
        for k in range(4):
            seen = np.zeros(m.sum(), bool)
            for f in train_folds(k):
                seen |= cov[f]
            unseen = ~seen
            in_test = unseen & cov[TEST[k]]
            r["folds"][f"FOLD_{k}"] = {
                "test_fold": TEST[k], "valid_fold": VALID[k],
                "n_seen": int(seen.sum()), "n_unseen": int(unseen.sum()),
                "pct_unseen": float(100 * unseen.mean()),
                "unseen_n_pos": int(y[unseen].sum()),
                "unseen_n_neg": int((y[unseen] == 0).sum()),
                "n_unseen_in_test_fold": int(in_test.sum()),
                "test_n_pos": int(y[in_test].sum()),
                "test_n_neg": int((y[in_test] == 0).sum()),
            }
            d = r["folds"][f"FOLD_{k}"]
            print(f"  {'FOLD_' + str(k):>8s} {d['n_seen']:9d} {d['n_unseen']:9d} "
                  f"{d['pct_unseen']:7.1f}% {d['unseen_n_pos']:10d} "
                  f"{d['unseen_n_neg']:10d} {d['n_unseen_in_test_fold']:13d}")
        rep[chrom] = r

    (out / "task4a_fold_coverage.json").write_text(json.dumps(rep, indent=2))

    print(f"\n{'=' * 78}\nGENOME-WIDE TOTALS (contrast A bins)\n{'=' * 78}")
    print(f"  {'model':>8s} {'seen':>10s} {'UNSEEN':>10s} {'%unseen':>8s} "
          f"{'unseen pos':>11s} {'unseen neg':>11s}")
    for k in range(4):
        s = sum(r["folds"][f"FOLD_{k}"]["n_seen"] for r in rep.values())
        u = sum(r["folds"][f"FOLD_{k}"]["n_unseen"] for r in rep.values())
        up = sum(r["folds"][f"FOLD_{k}"]["unseen_n_pos"] for r in rep.values())
        un = sum(r["folds"][f"FOLD_{k}"]["unseen_n_neg"] for r in rep.values())
        print(f"  {'FOLD_' + str(k):>8s} {s:10d} {u:10d} "
              f"{100 * u / (s + u):7.1f}% {up:11d} {un:11d}")
    print("\n  A probe needs both classes in the UNSEEN set. If unseen pos/neg are")
    print("  in the thousands, Task 4 is runnable on that fold.")
    print(f"\nwrote {out}/task4a_fold_coverage.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
