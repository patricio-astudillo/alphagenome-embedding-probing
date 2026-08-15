#!/usr/bin/env python
"""Task 10d — distribution audit of the designed panel (task8 method, no new AG
inference).

For each panel biosample: rank all 305 catalog DNase tracks by AUROC against its
peaks (averaged over chr1/chr11/chr22), controlling for the generic-openness floor
(AUROC of the mean over 305 tracks). Verdict per biosample:

  own-organ tracks NOT above floor / not top-concentrated -> GENUINELY held-out
  own-organ tracks above floor AND filling the top ranks   -> distribution-close
                                                              (fails; drop from panel)

amygdala is the POSITIVE CONTROL: expected to FAIL (brain, close to in-catalog
basal ganglia), demonstrating the audit rejects false "held-out" claims.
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
CHROMS = ["chr22", "chr11", "chr1"]

ORGAN_KW = {
    "cardiovascular_progenitor": ["cardi", "heart", "myocard", "ventric", "atri",
                                  "myoblast", "myocyte", "muscle", "aorta",
                                  "vascular", "endothel"],
    "nci_h446": ["lung", "carcinoma", "small cell", "pulmonar", "bronch",
                 "respiratory", "epitheli"],
    "kasumi_1": ["blood", "leukemi", "myeloid", "hematop", "lymph", "marrow",
                 "monocyte", "macrophage", "K562", "erythro", "CD34", "GM"],
    "vagina": ["vagina", "cervix", "uter", "reproduct", "endometri", "epitheli"],
    "activated_cd4_t_cell": ["T cell", "T-cell", "CD4", "CD8", "lymphocyte",
                             "thymus", "B cell", "leukocyte", "naive", "Jurkat",
                             "GM128", "lymphoblast"],
    "amygdala": ["brain", "amygdala", "cortex", "neuron", "nigra", "putamen",
                 "caudate", "hippocamp", "cerebell", "pallidus", "spinal",
                 "nerve", "glia", "astrocyte"],
}


def auroc(score, y):
    y = y.astype(int)
    p = int(y.sum()); n = int(y.size - p)
    if p < 20 or n < 20:
        return float("nan")
    r = rankdata(score)
    return (float(r[y == 1].sum()) - p * (p + 1) / 2.0) / (p * n)


def track_aurocs(chrom, peak_by_id):
    pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
    tab = pq.read_table(pp, columns=["bin_id", "dnase_tracks"])
    bids = tab.column("bin_id").to_pylist()
    T = tab.column("dnase_tracks").combine_chunks().flatten().to_numpy(
        zero_copy_only=False).astype(np.float32).reshape(len(bids), -1)[:, :305]
    idx = {b: i for i, b in enumerate(bids)}
    common = [b for b in peak_by_id.index if b in idx]
    rows = np.array([idx[b] for b in common])
    y = peak_by_id.loc[common].values.astype(int)
    Tc = T[rows]
    per = np.array([auroc(Tc[:, j], y) for j in range(305)])
    floor = auroc(Tc.mean(1), y)
    return per, floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="revision/results/task10")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META.read_text())
    by_idx = {int(e["track_index"]): e for e in meta}
    manifest = json.loads((DATA_ROOT / "peaks_panel" / "manifest.json").read_text())

    rep = {}
    for name, kws in ORGAN_KW.items():
        if manifest.get(name, {}).get("status") != "ok":
            print(f"\n{name}: no peaks fetched, skipping")
            continue
        print(f"\n{'='*88}\n{name}\n{'='*88}")
        per_chrom, floors = [], []
        for chrom in CHROMS:
            lp = DATA_ROOT / chrom / "labels" / f"{chrom}_{name}_panel_labels.parquet"
            if not lp.exists():
                continue
            pk = pd.read_parquet(lp).set_index("bin_id")[f"{name}_peak"]
            pt, fl = track_aurocs(chrom, pk)
            per_chrom.append(pt); floors.append(fl)
        A = np.nanmean(np.vstack(per_chrom), axis=0)
        floor = float(np.nanmean(floors))
        order = np.argsort(-A)

        organ_idx = np.array([j for j in range(305)
                              if any(k.lower() in by_idx[j]["biosample_name"].lower()
                                     for k in kws)])
        ranks = {j: int((A > A[j]).sum()) + 1 for j in range(305)}
        own_mean = float(np.nanmean(A[organ_idx])) if organ_idx.size else float("nan")
        own_top20 = int(sum(ranks[int(j)] <= 20 for j in organ_idx))
        best_own = int(organ_idx[np.argmax(A[organ_idx])]) if organ_idx.size else -1

        print(f"  floor(generic openness) = {floor:.3f}")
        print(f"  own-organ mean AUROC = {own_mean:.3f}  (margin {own_mean-floor:+.3f})"
              f"   own in top-20: {own_top20}/{organ_idx.size}")
        print(f"  top-6 tracks:")
        for j in order[:6]:
            j = int(j); e = by_idx[j]
            tag = " <-- OWN ORGAN" if j in set(organ_idx.tolist()) else ""
            print(f"    {A[j]:.3f} (+{A[j]-floor:+.3f}) trk{j:3d} "
                  f"{e['biosample_name'][:30]:<30s}{tag}")

        best_margin = (A[best_own] - floor) if best_own >= 0 else float("nan")
        # verdict: genuinely held-out iff no own-organ track meaningfully beats floor
        # AND own-organ not concentrated at the top
        held_out = (best_margin < 0.01) and (own_top20 <= max(1, organ_idx.size // 10))
        verdict = "GENUINELY HELD-OUT" if held_out else "distribution-close (DROP)"
        print(f"  best own-organ margin = {best_margin:+.3f}   "
              f"-> {verdict}")
        rep[name] = {"floor": floor, "own_organ_mean": own_mean,
                     "own_organ_margin": own_mean - floor,
                     "own_in_top20": own_top20, "n_own": int(organ_idx.size),
                     "best_own_margin": float(best_margin),
                     "best_own_track": (by_idx[best_own]["biosample_name"]
                                        if best_own >= 0 else None),
                     "held_out": bool(held_out),
                     "top6": [{"track": int(j), "name": by_idx[int(j)]["biosample_name"],
                               "auroc": float(A[int(j)]),
                               "margin": float(A[int(j)] - floor)} for j in order[:6]]}
        (out / "task10d_audit.json").write_text(json.dumps(rep, indent=2))

    print(f"\n{'='*88}\nPANEL AUDIT VERDICT\n{'='*88}")
    print(f"  {'biosample':>26s} {'floor':>6s} {'own-margin':>10s} "
          f"{'top20':>6s}  verdict")
    for name, r in rep.items():
        print(f"  {name:>26s} {r['floor']:6.3f} {r['best_own_margin']:+10.3f} "
              f"{r['own_in_top20']:>2d}/{r['n_own']:<3d}  "
              f"{'HELD-OUT' if r['held_out'] else 'distribution-close'}")
    print("\n  amygdala is the positive control -- expected 'distribution-close'.")
    print("  Keep only HELD-OUT biosamples in the final panel.")
    print(f"\nwrote {out}/task10d_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
