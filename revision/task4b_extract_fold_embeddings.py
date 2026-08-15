#!/usr/bin/env python
"""Task 4b — re-extract embeddings with a FOLD-SPECIFIC AlphaGenome model.

WHY. The published embeddings come from `model_all_folds`, and
`fold_intervals.get_fold_names(ALL_FOLDS, TRAIN)` returns all eight data folds --
so every evaluated sequence is IN-SAMPLE. Both reviewers are correct.

THE DESIGN. AlphaGenome's split is by genomic INTERVAL (Borzoi's
sequences_human.bed.gz, 8 folds), not by chromosome -- so there is no "held-out
chromosome". Seen and unseen bins are INTERLEAVED on the same chromosome. That
lets us do something better than the chromosome-holdout experiment the reviewer
imagined:

    extract once with ONE fold model, then compare probe AUROC on
    AG-SEEN bins vs AG-UNSEEN bins USING THE SAME WEIGHTS.

Same weights on both sides cancels any teacher-vs-distilled difference between the
fold checkpoints and the all-folds checkpoint, and holds chromosome, label
distribution and peak composition constant. The only thing that varies is whether
AlphaGenome saw that sequence in training.

Windowing, bin selection (closest-to-window-centre) and the 128 bp embedding head
are identical to 02_extract_embeddings.py, so the fold embeddings are drop-in
comparable with the published ones.

Only bins used by the classification tasks are stored (~3-6% of bins), which is a
~20x disk saving over the full-chromosome parquets.

Weights (ungated, already converted, same source as model_all_folds.safetensors):
    hf download gtca/alphagenome_pytorch model_fold_0.safetensors --local-dir .
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
GENOME_FA = "/mnt/local_data/data/deepmind/genome_embedding/hg38.fa"
INPUT_LENGTH = 131_072
STRIDE = 65_536
BIN_BP = 128
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def make_window_starts(chrom_len: int) -> list[int]:
    starts, s = [], 1
    while s <= chrom_len:
        starts.append(s)
        if s + INPUT_LENGTH - 1 >= chrom_len:
            break
        s += STRIDE
    return starts


def build_onehot(fa, chrom: str, start_1based: int) -> np.ndarray:
    seq = fa[chrom][start_1based - 1: start_1based - 1 + INPUT_LENGTH]
    oh = np.zeros((INPUT_LENGTH, 4), dtype=np.float32)
    for i, b in enumerate(seq):
        j = BASE_TO_IDX.get(b)
        if j is not None:
            oh[i, j] = 1.0
    return oh


def encode_window(model, oh: np.ndarray, device: str) -> np.ndarray:
    """(1024, 3072) 128bp embedding -- identical call to 02_extract_embeddings."""
    import torch
    x = torch.from_numpy(oh).unsqueeze(0).to(device)
    org = torch.tensor([0], dtype=torch.long, device=device)   # human
    with torch.inference_mode():
        emb = model.encode(x, organism_index=org)
    return emb["embeddings_128bp"][0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True,
                    help="e.g. .../weights/model_fold_0.safetensors")
    ap.add_argument("--fold", required=True, type=int, choices=[0, 1, 2, 3])
    ap.add_argument("--chroms", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--panel", default="five")
    a = ap.parse_args()

    from alphagenome_pytorch import AlphaGenome
    from pyfaidx import Fasta

    print(f"loading fold-{a.fold} weights: {a.weights}")
    model = AlphaGenome.from_pretrained(a.weights, device=a.device)
    model.eval()
    fa = Fasta(GENOME_FA, as_raw=True, sequence_always_upper=True)

    for chrom in a.chroms:
        out_dir = DATA_ROOT / chrom / f"embedding_fold{a.fold}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{chrom}_fold{a.fold}_128bp_emb.parquet"
        if out_path.exists():
            print(f"{chrom}: {out_path.name} exists, skipping")
            continue

        lab = pd.read_parquet(
            DATA_ROOT / chrom / "labels" / f"{chrom}_2x2_labels.parquet")
        need = np.zeros(len(lab), bool)
        for c in ["A", "B"]:
            need |= lab[f"{c}_pos_{a.panel}"].values
            need |= lab[f"{c}_neg_{a.panel}"].values
        wanted = dict(zip(lab.loc[need, "start"].values,
                          lab.loc[need, "bin_id"].values))
        chrom_len = len(fa[chrom])
        starts = make_window_starts(chrom_len)
        print(f"\n{chrom}: {chrom_len/1e6:.1f} Mb, {len(starts)} windows, "
              f"{len(wanted)} bins to store")

        store: dict[int, dict] = {}
        t0 = time.time()
        for wi, ws in enumerate(starts):
            emb = encode_window(model, build_onehot(fa, chrom, ws), a.device)
            n_bins, center = emb.shape[0], emb.shape[0] // 2
            for bi in range(n_bins):
                bstart = ws + bi * BIN_BP
                if bstart not in wanted:
                    continue
                cd = abs(bi - center)
                prev = store.get(bstart)
                if prev is None or cd < prev["center_distance"]:
                    store[bstart] = {"center_distance": int(cd),
                                     "embedding": emb[bi].astype(np.float32),
                                     "window_idx": wi}
            if (wi + 1) % 100 == 0 or wi == len(starts) - 1:
                el = time.time() - t0
                eta = el / (wi + 1) * (len(starts) - wi - 1)
                print(f"  window {wi+1}/{len(starts)}  stored={len(store)}  "
                      f"elapsed={el/60:.1f}m  eta={eta/60:.1f}m", flush=True)

        rows = []
        for bstart in sorted(store):
            info = store[bstart]
            rows.append({
                "bin_id": wanted[bstart], "chrom": chrom, "start": int(bstart),
                "end": int(bstart + BIN_BP - 1),
                "center_distance": info["center_distance"],
                "window_idx": info["window_idx"],
                "embedding": info["embedding"],
            })
        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False, row_group_size=50_000)
        print(f"  wrote {out_path}  ({len(df)} bins, "
              f"{out_path.stat().st_size/1e9:.2f} GB)")
        missing = len(wanted) - len(df)
        if missing:
            print(f"  NOTE: {missing} wanted bins had no covering window")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
