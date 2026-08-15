#!/usr/bin/env python
"""Task 4c — THE KILL GATE. Does the probe hold up on sequence AlphaGenome never saw?

DESIGN. Using ONE fold model's embeddings, train the probe on AG-SEEN bins and
evaluate it on two held-out sets drawn from the SAME coordinate-blocked CV folds:

    (1) SEEN bins in the test blocks    -- in-sample sequence
    (2) UNSEEN bins in the test blocks  -- out-of-sample sequence

Both are held-out genomic blocks, so neither has positional leakage. The ONLY
difference between them is whether AlphaGenome saw that sequence during training.
Same weights, same chromosome, same labels, same harness. A drop from (1) to (2)
is sequence novelty and nothing else.

A bin is UNSEEN by fold model k iff NO interval from any of k's six TRAINING folds
covers it. Borzoi's intervals overlap ~3.5x, so a bin can sit in several folds at
once -- assigning one fold per bin would overstate the unseen set.

Also reported:
  * the SAME bins scored with the published ALL-FOLDS embeddings. All-folds trained
    on all 8 folds, so those bins are in-sample for it. Comparing all-folds vs
    fold-k ON THE UNSEEN BINS measures what the leakage was worth -- but note this
    comparison is NOT immune to a teacher-vs-distilled difference between the
    checkpoints, whereas (1)-vs-(2) is. (1)-vs-(2) is the primary result.
  * a sanity check: fold-k vs all-folds on SEEN bins. These should be comparable.
    If the fold embeddings are broken, this is where it shows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib.bed_utils import overlaps_any_fast  # noqa: E402

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
BORZOI = ("https://github.com/calico/borzoi/raw/"
          "5c9358222b5026abb733ed5fb84f3f6c77239b37/data/sequences_human.bed.gz")

VALID = {0: "fold0", 1: "fold3", 2: "fold2", 3: "fold6"}
TEST = {0: "fold1", 1: "fold4", 2: "fold5", 3: "fold7"}
ALLF = [f"fold{i}" for i in range(8)]

N_BLOCKS, CV_TEST_BLOCKS, CV_N_FOLDS = 10, 2, 5
C, CLASS_WEIGHT, RANDOM_STATE = 1.0, "balanced", 42


def train_folds(k):
    return [f for f in ALLF if f not in (VALID[k], TEST[k])]


def assign_blocks(starts):
    edges = np.linspace(starts.min(), starts.max() + 1, N_BLOCKS + 1)
    return np.clip(np.searchsorted(edges, starts, side="right") - 1,
                   0, N_BLOCKS - 1).astype(np.int32)


def cv_folds():
    rng = np.random.default_rng(RANDOM_STATE)
    out = []
    for _ in range(CV_N_FOLDS):
        te = set(rng.choice(np.arange(N_BLOCKS), CV_TEST_BLOCKS,
                            replace=False).tolist())
        out.append((set(range(N_BLOCKS)) - te, te))
    return out


def load_parquet_emb(path, bin_ids_wanted):
    pf = pq.ParquetFile(path)
    rows, ids = [], []
    for b in pf.iter_batches(batch_size=50_000, columns=["bin_id", "embedding"]):
        d = b.to_pydict()
        for bid, e in zip(d["bin_id"], d["embedding"]):
            if bid in bin_ids_wanted:
                rows.append(np.asarray(e, dtype=np.float32))
                ids.append(bid)
    return np.stack(rows), ids


def boot_mean_ci(per_fold_ys, per_fold_scores, nb=1000, seed=0):
    """CI on the FOLD-AVERAGED AUROC.

    Do NOT pool predicted probabilities across CV folds: each fold has its own
    fitted scaler and model, so its probabilities are on their own scale and
    pooling them produces an AUROC that does not even contain the fold mean (that
    bug produced mean=0.6499 with CI [0.5798, 0.5991] in the first run).

    Instead resample WITHIN each fold, recompute that fold's AUROC, average across
    folds, and repeat -- giving the sampling distribution of the reported mean.
    """
    if not per_fold_ys:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    out = np.empty(nb)
    for b in range(nb):
        vals = []
        for y, s in zip(per_fold_ys, per_fold_scores):
            p, n = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            if p.size < 5 or n.size < 5:
                continue
            i = np.concatenate([rng.choice(p, p.size, True),
                                rng.choice(n, n.size, True)])
            vals.append(roc_auc_score(y[i], s[i]))
        out[b] = np.mean(vals) if vals else np.nan
    out = out[np.isfinite(out)]
    if not out.size:
        return float("nan"), float("nan")
    return tuple(float(v) for v in np.percentile(out, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--chroms", nargs="+", required=True)
    ap.add_argument("--panel", default="five")
    ap.add_argument("--contrast", default="A",
                    help="A = stage-matched (clean). B = the published contrast.")
    ap.add_argument("--out", default="revision/results/task4")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print("loading Borzoi fold intervals...")
    borzoi = pd.read_csv(BORZOI, sep="\t",
                         names=["chrom", "start", "end", "fold"])
    rep = {}

    for chrom in a.chroms:
        fold_path = (DATA_ROOT / chrom / f"embedding_fold{a.fold}"
                     / f"{chrom}_fold{a.fold}_128bp_emb.parquet")
        if not fold_path.exists():
            print(f"{chrom}: {fold_path} missing -- run task4b first")
            continue
        print(f"\n{'='*84}\n{chrom}  (fold {a.fold}, contrast {a.contrast})\n{'='*84}")

        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
        pos = lab[f"{a.contrast}_pos_{a.panel}"].values
        neg = lab[f"{a.contrast}_neg_{a.panel}"].values
        m = pos | neg
        sub = lab.loc[m].reset_index(drop=True)
        wanted = set(sub["bin_id"])

        Xf, ids = load_parquet_emb(fold_path, wanted)
        order = {b: i for i, b in enumerate(ids)}
        sub = sub[sub["bin_id"].isin(order)].reset_index(drop=True)
        Xf = Xf[np.array([order[b] for b in sub["bin_id"]])]

        # the published all-folds embeddings, same bins
        Xa, ids_a = load_parquet_emb(
            DATA_ROOT / chrom / "embedding" / f"{chrom}_128bp_emb.parquet",
            set(sub["bin_id"]))
        oa = {b: i for i, b in enumerate(ids_a)}
        Xa = Xa[np.array([oa[b] for b in sub["bin_id"]])]

        y = sub[f"{a.contrast}_pos_{a.panel}"].values.astype(int)
        bs = sub["start"].values.astype(np.int64)
        be = sub["end"].values.astype(np.int64)

        fin = np.isfinite(Xf).all(1) & np.isfinite(Xa).all(1)
        if not fin.all():
            print(f"  dropped {int((~fin).sum())} non-finite bins")
            Xf, Xa, y, bs, be = Xf[fin], Xa[fin], y[fin], bs[fin], be[fin]
            sub = sub.loc[fin].reset_index(drop=True)

        # SEEN / UNSEEN under this fold model
        bz = borzoi[borzoi.chrom == chrom]
        seen = np.zeros(len(y), bool)
        for f in train_folds(a.fold):
            iv = bz.loc[bz.fold == f, ["start", "end"]].values.astype(np.int64)
            iv = iv[np.argsort(iv[:, 0])]
            seen |= overlaps_any_fast(bs, be, iv)
        unseen = ~seen
        blocks = assign_blocks(bs)

        print(f"  bins={len(y)}  SEEN={int(seen.sum())}  UNSEEN={int(unseen.sum())}"
              f"  (unseen pos={int(y[unseen].sum())}, "
              f"neg={int((y[unseen] == 0).sum())})")

        res = {k: [] for k in ["fold_seen", "fold_unseen",
                               "allfolds_seen", "allfolds_unseen"]}
        pooled = {k: ([], []) for k in res}

        for fi, (tr_b, te_b) in enumerate(cv_folds()):
            tr = np.isin(blocks, list(tr_b)) & seen       # ALWAYS train on SEEN
            te = np.isin(blocks, list(te_b))
            te_s, te_u = te & seen, te & unseen
            if len(np.unique(y[tr])) < 2:
                continue

            for tag, X in [("fold", Xf), ("allfolds", Xa)]:
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(C=C, max_iter=2000,
                                         class_weight=CLASS_WEIGHT,
                                         random_state=RANDOM_STATE,
                                         solver="lbfgs")
                clf.fit(sc.transform(X[tr]), y[tr])
                for sub_tag, mask in [("seen", te_s), ("unseen", te_u)]:
                    if mask.sum() < 20 or len(np.unique(y[mask])) < 2:
                        continue
                    s = clf.predict_proba(sc.transform(X[mask]))[:, 1]
                    res[f"{tag}_{sub_tag}"].append(roc_auc_score(y[mask], s))
                    pooled[f"{tag}_{sub_tag}"][0].append(y[mask])
                    pooled[f"{tag}_{sub_tag}"][1].append(s)

        def ms(k):
            v = np.array(res[k])
            return ((float(v.mean()), float(v.std())) if v.size
                    else (float("nan"), float("nan")))

        print(f"\n  {'evaluation':<44s} {'AUROC':>7s} {'fold SD':>8s}  "
              f"95% CI of the mean")
        entry = {"n_seen": int(seen.sum()), "n_unseen": int(unseen.sum()),
                 "n_unseen_pos": int(y[unseen].sum()),
                 "n_unseen_neg": int((y[unseen] == 0).sum())}
        for k, lbl in [
            ("fold_seen",      f"fold-{a.fold} emb, SEEN bins   (in-sample seq)"),
            ("fold_unseen",    f"fold-{a.fold} emb, UNSEEN bins (OUT-of-sample)"),
            ("allfolds_seen",  "all-folds emb, SEEN bins   (published setting)"),
            ("allfolds_unseen", "all-folds emb, UNSEEN bins (in-sample for it!)"),
        ]:
            mu, sd = ms(k)
            lo, hi = boot_mean_ci(pooled[k][0], pooled[k][1])
            entry[k] = {"auroc_mean": mu, "fold_sd": sd, "ci95": [lo, hi],
                        "per_fold": res[k]}
            print(f"  {lbl:<44s} {mu:7.4f} {sd:8.4f}  [{lo:.4f}, {hi:.4f}]")

        # ---- difference-in-differences ----------------------------------
        # SEEN and UNSEEN bins are DIFFERENT GENOMIC REGIONS, so they may differ in
        # intrinsic difficulty (GC, gene density, peak strength) regardless of what
        # AG saw. The all-folds model saw BOTH sets, so its seen-vs-unseen gap is
        # pure region difficulty. Subtracting it isolates sequence novelty.
        d_fold = (entry["fold_seen"]["auroc_mean"]
                  - entry["fold_unseen"]["auroc_mean"])
        d_all = (entry["allfolds_seen"]["auroc_mean"]
                 - entry["allfolds_unseen"]["auroc_mean"])
        did = d_fold - d_all
        d_leak = (entry["allfolds_unseen"]["auroc_mean"]
                  - entry["fold_unseen"]["auroc_mean"])
        entry["drop_seen_minus_unseen_fold"] = float(d_fold)
        entry["drop_seen_minus_unseen_allfolds"] = float(d_all)
        entry["difference_in_differences"] = float(did)
        entry["allfolds_minus_fold_on_unseen"] = float(d_leak)

        print(f"\n  raw seen-unseen gap, fold-{a.fold} weights   = {d_fold:+.4f}"
              f"   (confounded by region difficulty)")
        print(f"  raw seen-unseen gap, ALL-FOLDS weights  = {d_all:+.4f}"
              f"   (pure region difficulty: it saw both)")
        print(f"  PRIMARY  difference-in-differences       = {did:+.4f}")
        print(f"           ^ sequence novelty, region difficulty removed")
        print(f"  SECONDARY all-folds - fold-{a.fold} on unseen    = {d_leak:+.4f}"
              f"   (NOT immune to teacher-vs-distilled)")
        print(f"  [fold SD is ~{entry['fold_seen']['fold_sd']:.3f}; a difference "
              f"smaller than that is noise, not a result]")
        rep[chrom] = entry
        del Xf, Xa

        (out / f"task4c_fold{a.fold}_{a.contrast}.json").write_text(
            json.dumps(rep, indent=2))

    if rep:
        print(f"\n{'='*84}\nSUMMARY (fold {a.fold}, contrast {a.contrast})\n{'='*84}")
        for k, lbl in [("fold_seen", "fold emb, SEEN"),
                       ("fold_unseen", "fold emb, UNSEEN"),
                       ("allfolds_seen", "all-folds, SEEN"),
                       ("allfolds_unseen", "all-folds, UNSEEN")]:
            v = np.array([r[k]["auroc_mean"] for r in rep.values()])
            v = v[np.isfinite(v)]
            print(f"  {lbl:<24s} {v.mean():.4f} +/- {v.std():.4f}")
        d = np.array([r["difference_in_differences"] for r in rep.values()])
        raw = np.array([r["drop_seen_minus_unseen_fold"] for r in rep.values()])
        sds = np.array([r["fold_seen"]["fold_sd"] for r in rep.values()])
        print(f"\n  raw seen-unseen gap (fold weights)      = {raw.mean():+.4f} "
              f"+/- {raw.std():.4f}")
        print(f"  SEQUENCE-NOVELTY EFFECT (diff-in-diff)  = {d.mean():+.4f} "
              f"+/- {d.std():.4f}   over {len(d)} chromosome(s)")
        print(f"  typical within-chromosome fold SD       =  {sds.mean():.4f}"
              f"   <- the noise floor")
        print("\n  |effect| < noise floor -> the probe does NOT depend on AG having")
        print("                            seen the sequence. 'Generalization' is")
        print("                            defensible.")
        print("  large POSITIVE          -> the probe collapses on unseen sequence.")
        print("                            The paper's central framing must change.")
    print(f"\nwrote {out}/task4c_fold{a.fold}_{a.contrast}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
