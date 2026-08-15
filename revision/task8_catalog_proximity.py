#!/usr/bin/env python
"""Task 8 — catalog-proximity audit for the three held-out biosamples.

Reviewer 2: the held-out claim rests on exact ontology-identifier ABSENCE from AG's
305-track DNase catalog, but identifier-absence != distribution-absence -- a
near-identical biosample may sit in the catalog under a different identifier, so
the task may be effectively in-distribution.

Two proximity measures per held-out biosample:

  A. DISTRIBUTION proximity (the decisive one). Rank all 305 catalog DNase tracks
     by how well each PREDICTS the held-out biosample's ENCODE peaks (AUROC of the
     track's predicted signal vs the held-out peak label, over all chrom bins,
     averaged across chr1/chr11/chr22). The top track is "the closest thing AG
     actually saw", measured behaviourally rather than by ontology string. If some
     catalog track hits ~0.95, AG effectively has that biosample under another ID.

  B. ANNOTATION proximity (context). Catalog entries sharing biosample_type and
     organ system, and the nearest by name -- does AG have a cardiac muscle cell but
     not a cardiac myoblast? a midbrain tissue but not substantia nigra? another
     lung carcinoma line?

Honest calibration: the SELF-track AUROC of a truly in-catalog biosample is ~0.95+
(Task 1: heart-RV self-ID 0.985, skeletal-muscle 0.959). So a held-out biosample
whose best catalog match is well below that is genuinely out-of-distribution; one
whose best match approaches it is effectively in-distribution.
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

HOLDOUTS = {
    "cardiac_myoblast": {"curie": "CL:0010021", "type": "in_vitro_differentiated_cells",
                         "organ_kw": ["heart", "cardiac", "myoblast", "muscle",
                                      "ventric", "atri", "myocard"]},
    "substantia_nigra": {"curie": "UBERON:0002038", "type": "tissue",
                         "organ_kw": ["brain", "nigra", "midbrain", "neuron",
                                      "cortex", "cerebell", "spinal", "nerve",
                                      "putamen", "caudate", "gyrus", "cingul"]},
    "nci_h510a": {"curie": "EFO:0006693", "type": "cell_line",
                  "organ_kw": ["lung", "carcinoma", "cancer", "tumor", "small cell",
                               "pulmonar", "bronch", "epitheli"]},
}


def auroc(score, y):
    y = y.astype(int)
    p = int(y.sum()); n = int(y.size - p)
    if p < 20 or n < 20:
        return float("nan")
    r = rankdata(score)
    return (float(r[y == 1].sum()) - p * (p + 1) / 2.0) / (p * n)


def track_auroc_all(chrom, y_by_bin):
    """AUROC of every one of the 305 tracks vs the holdout peak label, plus the
    generic-openness floor = AUROC of the mean over all 305 tracks (pan-tissue
    accessibility). Returns (per_track (305,), floor scalar)."""
    pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
    tab = pq.read_table(pp, columns=["bin_id", "dnase_tracks"])
    bids = tab.column("bin_id").to_pylist()
    T = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
        zero_copy_only=False).astype(np.float32).reshape(len(bids), -1)[:, :305]
    ymap = dict(zip(bids, range(len(bids))))
    common = [b for b in y_by_bin.index if b in ymap]
    rows = np.array([ymap[b] for b in common])
    y = y_by_bin.loc[common].values.astype(int)
    Tc = T[rows]
    out = np.array([auroc(Tc[:, j], y) for j in range(305)])
    floor = auroc(Tc.mean(axis=1), y)     # pan-tissue openness baseline
    return out, floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr22", "chr11", "chr1"])
    ap.add_argument("--out", default="revision/results/task8")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META.read_text())
    by_idx = {int(e["track_index"]): e for e in meta}

    rep = {}
    for name, info in HOLDOUTS.items():
        print(f"\n{'='*90}\n{name}  ({info['curie']}, {info['type']})\n{'='*90}")

        # ---- A. distribution proximity, floor-controlled ----
        per_chrom, floors = [], []
        for chrom in a.chroms:
            hp = DATA_ROOT / chrom / "labels" / f"{chrom}_{name}_holdout_labels.parquet"
            if not hp.exists():
                continue
            hd = pd.read_parquet(hp).set_index("bin_id")[f"{name}_peak"]
            pt, fl = track_auroc_all(chrom, hd)
            per_chrom.append(pt); floors.append(fl)
        A = np.nanmean(np.vstack(per_chrom), axis=0)
        floor = float(np.nanmean(floors))     # generic pan-tissue openness AUROC
        order = np.argsort(-A)

        # is this biosample's OWN organ system elevated above the floor / others?
        organ_idx = np.array([int(e["track_index"]) for e in meta
                              if any(k in e["biosample_name"].lower()
                                     for k in info["organ_kw"])])
        other_idx = np.array([j for j in range(305) if j not in set(organ_idx)])
        own_mean = float(np.nanmean(A[organ_idx])) if organ_idx.size else float("nan")
        oth_mean = float(np.nanmean(A[other_idx]))
        # rank of own-organ tracks among all 305 (1 = best); median
        ranks = {int(j): int((A > A[j]).sum()) + 1 for j in range(305)}
        own_median_rank = float(np.median([ranks[int(j)] for j in organ_idx])) \
            if organ_idx.size else float("nan")
        n_own_in_top20 = int(sum(ranks[int(j)] <= 20 for j in organ_idx))

        print(f"  GENERIC-OPENNESS FLOOR (mean of 305 tracks) = {floor:.3f}")
        print(f"    -> absolute AUROC is dominated by openness; the real question is")
        print(f"       whether OWN-ORGAN tracks beat this floor and the other organs.")
        print(f"    own-organ tracks:  mean AUROC {own_mean:.3f}  "
              f"(floor {floor:.3f}, other-organ {oth_mean:.3f})")
        print(f"    own-organ median rank among 305: {own_median_rank:.0f}   "
              f"in top-20: {n_own_in_top20}/{organ_idx.size}")

        print("\n  A. top-10 catalog tracks predicting this biosample's peaks "
              "(margin = AUROC - floor)")
        top = []
        for j in order[:10]:
            j = int(j); e = by_idx[j]
            in_organ = j in set(organ_idx.tolist())
            top.append({"track": j, "auroc": float(A[j]),
                        "margin_over_floor": float(A[j] - floor),
                        "biosample": e["biosample_name"], "type": e["biosample_type"],
                        "own_organ": in_organ,
                        "curie": e["ontology_curie"], "life_stage": e.get("biosample_life_stage")})
            tag = "  <-- OWN ORGAN" if in_organ else ""
            print(f"     {A[j]:.3f}  (+{A[j]-floor:+.3f})  trk{j:3d}  "
                  f"{e['biosample_name'][:30]:<30s} {e['biosample_type']:<26s}"
                  f"{tag}")

        # ---- B. annotation proximity ----
        same_type = [e for e in meta if e["biosample_type"] == info["type"]]
        organ = [e for e in meta
                 if any(k in e["biosample_name"].lower() for k in info["organ_kw"])]
        print(f"\n  B. ANNOTATION proximity")
        print(f"     same biosample_type ({info['type']}): {len(same_type)} catalog "
              f"tracks")
        print(f"     same organ system (by name kw): {len(organ)} catalog tracks:")
        for e in sorted(organ, key=lambda x: -x["nonzero_mean"])[:12]:
            best = float(A[int(e["track_index"])])
            print(f"       trk{int(e['track_index']):3d}  "
                  f"{e['biosample_name'][:32]:<32s} {e['biosample_type']:<26s} "
                  f"(predicts these peaks @ {best:.3f})")

        best_track = int(order[0])
        best_own = int(organ_idx[np.argmax(A[organ_idx])]) if organ_idx.size else -1
        rep[name] = {
            "curie": info["curie"], "biosample_type": info["type"],
            "generic_openness_floor": floor,
            "best_catalog_track": {"track": best_track, "auroc": float(A[best_track]),
                                   "margin_over_floor": float(A[best_track] - floor),
                                   "biosample": by_idx[best_track]["biosample_name"],
                                   "own_organ": best_track in set(organ_idx.tolist())},
            "own_organ_mean_auroc": own_mean, "other_organ_mean_auroc": oth_mean,
            "own_organ_median_rank": own_median_rank,
            "own_organ_in_top20": n_own_in_top20, "n_own_organ_tracks": int(organ_idx.size),
            "best_own_organ_track": ({"track": best_own,
                                      "biosample": by_idx[best_own]["biosample_name"],
                                      "auroc": float(A[best_own]),
                                      "margin_over_floor": float(A[best_own] - floor)}
                                     if best_own >= 0 else None),
            "top10_distribution": top,
        }
        (out / "task8_catalog_proximity.json").write_text(json.dumps(rep, indent=2))

    print(f"\n{'='*90}\nSUMMARY — floor-controlled catalog proximity\n{'='*90}")
    print(f"  {'held-out':>17s} {'floor':>6s} {'own-organ':>9s} {'own-top20':>9s} "
          f"{'best-own':>26s} {'margin':>7s}")
    for name, r in rep.items():
        bo = r["best_own_organ_track"]
        print(f"  {name:>17s} {r['generic_openness_floor']:6.3f} "
              f"{r['own_organ_mean_auroc']:9.3f} "
              f"{r['own_organ_in_top20']:>2d}/{r['n_own_organ_tracks']:<6d} "
              f"{(bo['biosample'][:26] if bo else '-'):>26s} "
              f"{(bo['margin_over_floor'] if bo else 0):+7.3f}")
    print("\n  Interpretation (controlling for the generic-openness floor):")
    print("   own-organ tracks NOT above floor / not concentrated at top")
    print("      -> genuinely held-out; the high absolute AUROC was generic openness.")
    print("   own-organ tracks well above floor AND filling the top ranks")
    print("      -> a near-identical biosample IS in the catalog under another ID;")
    print("         the held-out claim is weak for that biosample (Reviewer 2 right).")
    print(f"\nwrote {out}/task8_catalog_proximity.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
