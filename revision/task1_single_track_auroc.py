#!/usr/bin/env python
"""Task 1 — independent reimplementation of the single-track DNase AUROC.

Written from the data schema, not from phase_d_02_compare_heads.py. Two
questions:

  Q1 (reproduction). Load the (n_bins, 384) DNase track matrix and the
      cardiac_consistent / noncardiac_only labels, compute per-track AUROC
      directly, and compare against the published Figure 3B numbers.

  Q2 (mapping validity). The biosample -> track-index map used by the paper
      is resolved against DeepMind's *hosted API* DNase catalog, which has
      305 human tracks (indices 0..304). The *local* alphagenome_pytorch
      model emits 384 DNase tracks per bin. 305 human + 79 mouse = 384. So
      the map is only valid if the local head's columns coincide with the
      API's human track order. Nothing in the pipeline checks that.

      We have ENCODE peak calls for all nine biosamples, so the mapping is
      empirically testable and needs no code review to settle: the *true*
      kidney track must be the single best predictor of kidney_in_peak. For
      each biosample we AUROC all 384 columns against that biosample's own
      peaks and report where the maximum actually lands.

AUROC here is the rank-based Mann-Whitney form, tie-corrected:
    AUC = (sum(ranks of positives) - n_p(n_p+1)/2) / (n_p * n_n)
cross-checked against sklearn on a sample of tracks.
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
META = DATA_ROOT / "track_metadata" / "track_metadata_dnase.json"

# The nine biosamples and the UBERON CURIEs the paper resolves them by.
BIOSAMPLE_CURIES = {
    "heart_left_ventricle":  "UBERON:0002084",
    "heart_right_ventricle": "UBERON:0002080",
    "heart_right_atrium":    "UBERON:0006631",
    "heart_left_atrium":     "UBERON:0002079",
    "liver":                 "UBERON:0002107",
    "brain":                 "UBERON:0000955",
    "kidney":                "UBERON:0002113",
    "skeletal_muscle":       "UBERON:0001774",
    "lung":                  "UBERON:0002048",
}


def auroc_from_ranks(ranks: np.ndarray, y: np.ndarray) -> float:
    """Tie-corrected Mann-Whitney AUROC given precomputed ranks of the score."""
    n_p = int(y.sum())
    n_n = int(y.size - n_p)
    if n_p == 0 or n_n == 0:
        return float("nan")
    s_pos = float(ranks[y == 1].sum())
    return (s_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def auroc(scores: np.ndarray, y: np.ndarray) -> float:
    return auroc_from_ranks(rankdata(scores), y)


def bootstrap_auroc(scores: np.ndarray, y: np.ndarray, n_boot: int = 1000,
                    seed: int = 0) -> tuple[float, float, float]:
    """Stratified bootstrap (resample positives and negatives separately)."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    s_pos, s_neg = scores[pos], scores[neg]
    out = np.empty(n_boot)
    for b in range(n_boot):
        bp = rng.choice(s_pos, size=s_pos.size, replace=True)
        bn = rng.choice(s_neg, size=s_neg.size, replace=True)
        sc = np.concatenate([bp, bn])
        yy = np.concatenate([np.ones(bp.size, dtype=int),
                             np.zeros(bn.size, dtype=int)])
        out[b] = auroc_from_ranks(rankdata(sc), yy)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(out.mean()), float(lo), float(hi)


def load_tracks(chrom: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Return (X (n_bins, n_tracks) float32, label_df) aligned on bin_id."""
    pred_path = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
    lab_path = DATA_ROOT / chrom / "labels" / f"{chrom}_bin_labels.parquet"

    labels = pd.read_parquet(lab_path)
    tab = pq.read_table(pred_path, columns=["bin_id", "dnase_tracks"])
    bin_ids = tab.column("bin_id").to_pylist()
    flat = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
        zero_copy_only=False).astype(np.float32)
    n = len(bin_ids)
    X = flat.reshape(n, -1)
    del flat, tab

    pred_order = pd.DataFrame({"bin_id": bin_ids,
                               "row": np.arange(n, dtype=np.int64)})
    merged = labels.merge(pred_order, on="bin_id", how="inner")
    X = X[merged["row"].values]
    merged = merged.drop(columns=["row"]).reset_index(drop=True)
    return X, merged


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="revision/results/task1")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META.read_text())
    curie_to_idx: dict[str, list[int]] = {}
    for e in meta:
        curie_to_idx.setdefault((e.get("ontology_curie") or "").strip(),
                                []).append(int(e["track_index"]))
    assumed = {name: curie_to_idx.get(curie, [])
               for name, curie in BIOSAMPLE_CURIES.items()}

    report: dict = {"n_catalog_tracks": len(meta), "assumed_indices": assumed,
                    "chroms": {}}
    print(f"API DNase catalog: {len(meta)} human tracks (indices "
          f"{min(int(e['track_index']) for e in meta)}.."
          f"{max(int(e['track_index']) for e in meta)})")

    for chrom in args.chroms:
        print(f"\n{'=' * 70}\n{chrom}\n{'=' * 70}")
        X, lab = load_tracks(chrom)
        n_bins, n_tracks = X.shape
        print(f"loaded X = {X.shape}  (predict tensor has {n_tracks} tracks; "
              f"catalog has {len(meta)})")

        keep = (lab["cardiac_consistent"] | lab["noncardiac_only"]).values
        y = lab["cardiac_consistent"].values.astype(int)
        y_keep = y[keep]
        Xk = X[keep]
        print(f"discriminative bins: {keep.sum()}  "
              f"(pos={y_keep.sum()}, neg={(y_keep == 0).sum()})")

        # ---- Rank every track once, on the classifier bins and on all bins.
        ranks_keep = np.empty(Xk.shape, dtype=np.float64)
        for j in range(n_tracks):
            ranks_keep[:, j] = rankdata(Xk[:, j])

        # Q1: reproduce the published per-biosample single-track AUROC.
        repro = {}
        for name, idxs in assumed.items():
            if not idxs:
                continue
            j = idxs[0]
            a = auroc_from_ranks(ranks_keep[:, j], y_keep)
            m, lo, hi = bootstrap_auroc(Xk[:, j], y_keep, n_boot=args.n_boot,
                                        seed=abs(hash(name)) % 2**31)
            repro[name] = {"assumed_track_index": j, "auroc": a,
                           "boot_mean": m, "ci95": [lo, hi]}
            print(f"  [{name:>22s}] track {j:3d}  AUROC = {a:.4f}  "
                  f"95% CI [{lo:.4f}, {hi:.4f}]")

        # Cross-check our AUROC against sklearn on the nine tracks.
        from sklearn.metrics import roc_auc_score
        maxdiff = max(
            abs(repro[n_]["auroc"]
                - roc_auc_score(y_keep, Xk[:, repro[n_]["assumed_track_index"]]))
            for n_ in repro)
        print(f"  max |ours - sklearn| = {maxdiff:.2e}")

        # Q2: empirical mapping test. For each biosample, AUROC ALL 384 columns
        # against that biosample's OWN peak calls, over all bins. The true track
        # for a biosample should top this ranking by a wide margin.
        selfid = {}
        peak_cols = {n_: lab[f"{n_}_in_peak"].values.astype(int)
                     for n_ in BIOSAMPLE_CURIES}
        all_auc = np.empty((n_tracks, len(peak_cols)), dtype=np.float64)
        names = list(peak_cols)
        for j in range(n_tracks):
            rj = rankdata(X[:, j])
            for k, n_ in enumerate(names):
                all_auc[j, k] = auroc_from_ranks(rj, peak_cols[n_])

        print(f"\n  --- empirical self-identification (AUROC vs own peaks, "
              f"all {n_bins} bins) ---")
        for k, n_ in enumerate(names):
            col = all_auc[:, k]
            best = int(np.argmax(col))
            j = assumed[n_][0] if assumed[n_] else -1
            at_assumed = float(col[j]) if j >= 0 else float("nan")
            rank_of_assumed = int((col > at_assumed).sum()) + 1 if j >= 0 else -1
            selfid[n_] = {
                "assumed_track_index": j,
                "auroc_at_assumed": at_assumed,
                "rank_of_assumed_among_384": rank_of_assumed,
                "best_track_index": best,
                "auroc_at_best": float(col[best]),
            }
            flag = "  <-- MISMATCH" if best != j else "  ok"
            print(f"  [{n_:>22s}] assumed {j:3d} (AUROC {at_assumed:.3f}, "
                  f"rank {rank_of_assumed:3d}/384) | best {best:3d} "
                  f"(AUROC {col[best]:.3f}){flag}")

        report["chroms"][chrom] = {
            "n_bins": int(n_bins), "n_tracks": int(n_tracks),
            "n_discriminative_bins": int(keep.sum()),
            "n_pos": int(y_keep.sum()), "n_neg": int((y_keep == 0).sum()),
            "reproduction": repro,
            "self_identification": selfid,
            "sklearn_maxdiff": float(maxdiff),
        }
        np.save(out_dir / f"{chrom}_all384_vs_own_peaks_auroc.npy", all_auc)
        del X, Xk, ranks_keep

    (out_dir / "task1_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_dir / 'task1_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
