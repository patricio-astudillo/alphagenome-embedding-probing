#!/usr/bin/env python
"""Task 1d — is local DNase column j the same track as API DNase track j?

WHY. The paper's head-based results index the local alphagenome_pytorch DNase
output (384 columns) with track indices resolved against DeepMind's *hosted API*
DNase catalog (305 human tracks, indices 0..304). Nothing has ever checked that
those two index spaces agree per-track. The existing equivalence check
(genome_embedding/stage0/01_api_equivalence_check.py:78-80) *slices* the local
output to the API's width and correlates in aggregate -- it assumes the mapping
rather than testing it.

We now have strong evidence something is off: local column 262, which the
catalog calls "kidney | tissue | adult", ranks 262/305 on the strict
kidney-specificity task (AUROC 0.44, below chance), prefers cardiac chromatin to
real kidney peaks (0.66 > 0.5), and correlates rho ~ 0.98 with the heart tracks.

THE TEST. Run the local port and the hosted API on the SAME intervals, bin the
API's 1 bp DNASE output down to the local head's 128 bp bins, and correlate all
305 x 305 column pairs. If column j is track j, the correlation matrix is
diagonal. Any permutation shows up as an off-diagonal argmax, and we recover the
true mapping.

Needs ALPHAGENOME_API_KEY. Run:
    python revision/task1d_api_column_check.py --n-windows 3
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

GENOME_FA = "/mnt/local_data/data/deepmind/genome_embedding/hg38.fa"
WEIGHTS = "/mnt/local_data/data/deepmind/genome_embedding/weights/model_all_folds.safetensors"
META = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac/track_metadata/track_metadata_dnase.json")
INPUT_LENGTH = 131_072
BIN = 128
N_HUMAN = 305

# Well inside chr22, away from the centromere/telomere.
DEFAULT_STARTS = [23_000_001, 30_000_001, 37_000_001, 41_000_001]

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def build_onehot(chrom: str, start_1based: int, length: int) -> np.ndarray:
    from pyfaidx import Fasta
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)
    seq = fa[chrom][start_1based - 1: start_1based - 1 + length]
    oh = np.zeros((length, 4), dtype=np.float32)
    for i, b in enumerate(seq):
        j = BASE_TO_IDX.get(b)
        if j is not None:
            oh[i, j] = 1.0
    return oh


def local_dnase(model, oh: np.ndarray) -> np.ndarray:
    """(1024, 384) 128bp DNase head, exactly as phase_d_01 does it."""
    import torch
    x = torch.from_numpy(oh).unsqueeze(0)
    org = torch.tensor([0], dtype=torch.long)  # human
    with torch.inference_mode():
        out = model.predict(x, organism_index=org)
    return out["dnase"][BIN][0].cpu().numpy()


def api_dnase(api_model, chrom: str, start_1based: int):
    """Returns (values (L, n_tracks) at 1bp, metadata DataFrame)."""
    from alphagenome.data import genome
    from alphagenome.models import dna_client
    iv = genome.Interval(chromosome=chrom, start=start_1based - 1,
                         end=start_1based - 1 + INPUT_LENGTH)
    out = api_model.predict_interval(
        interval=iv,
        requested_outputs=[dna_client.OutputType.DNASE],
        ontology_terms=None,          # None = every biosample (all 305 tracks)
        organism=dna_client.Organism.HOMO_SAPIENS,
    )
    td = out.dnase
    return np.asarray(td.values), td.metadata


def to_128bp(v: np.ndarray) -> np.ndarray:
    """(L, T) at 1bp -> (L/128, T) by mean, matching a 128bp binned head."""
    L, T = v.shape
    return v.reshape(L // BIN, BIN, T).mean(axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", default="chr22")
    ap.add_argument("--n-windows", type=int, default=3)
    ap.add_argument("--out", default="revision/results/task1")
    a = ap.parse_args()
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("ALPHAGENOME_API_KEY"):
        print("ERROR: set ALPHAGENOME_API_KEY")
        return 2

    from alphagenome.models import dna_client
    from alphagenome_pytorch import AlphaGenome

    print("loading local model (CPU)...")
    model = AlphaGenome.from_pretrained(WEIGHTS, device="cpu")
    model.eval()
    print("connecting to API...")
    api_model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])

    starts = DEFAULT_STARTS[: a.n_windows]
    loc_all, api_all = [], []
    api_meta = None
    for s in starts:
        print(f"  window {a.chrom}:{s}-{s + INPUT_LENGTH}")
        oh = build_onehot(a.chrom, s, INPUT_LENGTH)
        loc = local_dnase(model, oh)                     # (1024, 384)
        av, meta = api_dnase(api_model, a.chrom, s)      # (131072, 305)
        api_meta = meta
        a128 = to_128bp(av)                              # (1024, 305)
        print(f"    local {loc.shape}  api {av.shape} -> {a128.shape}")
        loc_all.append(loc[:, :N_HUMAN])
        api_all.append(a128)

    L = np.concatenate(loc_all, 0)   # (n_bins, 305)
    A = np.concatenate(api_all, 0)   # (n_bins, 305)
    print(f"\nstacked: local {L.shape}  api {A.shape}")

    # Column-wise Pearson correlation matrix, local (rows) x api (cols).
    def z(M):
        M = M - M.mean(0)
        sd = M.std(0)
        sd[sd == 0] = 1.0
        return M / sd
    C = (z(L).T @ z(A)) / L.shape[0]      # (305, 305)

    diag = np.diag(C)
    argmax_api = C.argmax(1)
    identity_frac = float((argmax_api == np.arange(N_HUMAN)).mean())

    meta_rows = api_meta.reset_index(drop=True).to_dict("records")
    catalog = {int(e["track_index"]): e for e in json.loads(META.read_text())}

    print(f"\n=== column identity ===")
    print(f"  mean diagonal r          : {diag.mean():.4f}")
    print(f"  median diagonal r        : {np.median(diag):.4f}")
    print(f"  cols where argmax == self: {identity_frac * 100:.1f}%  "
          f"({int((argmax_api == np.arange(N_HUMAN)).sum())}/{N_HUMAN})")

    bad = np.flatnonzero(argmax_api != np.arange(N_HUMAN))
    print(f"\n  {len(bad)} columns whose best API match is NOT themselves:")
    for j in bad[:40]:
        j = int(j)
        k = int(argmax_api[j])
        nm_l = catalog.get(j, {}).get("biosample_name", "?")
        nm_a = meta_rows[k].get("biosample_name", "?") if k < len(meta_rows) else "?"
        print(f"    local {j:3d} ({nm_l[:26]:<26s}) r_self={diag[j]:+.3f} "
              f"-> best api {k:3d} ({nm_a[:26]:<26s}) r={C[j, k]:+.3f}")

    print(f"\n=== the kidney column (262) ===")
    k = int(argmax_api[262])
    print(f"  local 262 vs api 262   : r = {C[262, 262]:+.4f}")
    print(f"  local 262 best api match: {k} "
          f"({meta_rows[k].get('biosample_name', '?')}) r = {C[262, k]:+.4f}")
    j2 = int(C[:, 262].argmax())
    print(f"  api kidney (262) best local match: col {j2} "
          f"({catalog.get(j2, {}).get('biosample_name', '?')}) r = {C[j2, 262]:+.4f}")

    np.save(out_dir / "task1d_corr_local_x_api.npy", C)
    res = {
        "chrom": a.chrom, "window_starts": starts,
        "n_bins": int(L.shape[0]),
        "mean_diag_r": float(diag.mean()),
        "median_diag_r": float(np.median(diag)),
        "identity_fraction": identity_frac,
        "n_mismatched_columns": int(len(bad)),
        "mismatched": [
            {"local_col": int(j), "local_name": catalog.get(int(j), {}).get("biosample_name"),
             "r_self": float(diag[j]), "best_api_col": int(argmax_api[j]),
             "best_api_name": meta_rows[int(argmax_api[j])].get("biosample_name"),
             "r_best": float(C[j, argmax_api[j]])}
            for j in bad
        ],
        "kidney_262": {
            "r_local262_vs_api262": float(C[262, 262]),
            "local262_best_api_col": k,
            "local262_best_api_name": meta_rows[k].get("biosample_name"),
            "api262_best_local_col": j2,
        },
    }
    (out_dir / "task1d_api_column_check.json").write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out_dir/'task1d_api_column_check.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
