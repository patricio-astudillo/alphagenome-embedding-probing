#!/usr/bin/env python
"""Step 2: Tile a chromosome with overlapping AG windows, encode each, save
per-bin embeddings.

For each window, encode() returns (1024, 3072) — one 128bp embedding per
bin. With 50% overlap, each genomic 128bp bin lies in 2 windows. We keep,
for each unique bin, the embedding from whichever window has that bin
closest to its center (least U-Net edge bias).

Resume-safe: per-window completion is recorded in a JSON state file. Bin
data is checkpointed periodically (every `checkpoint_interval` windows; 5
by default, 50 for chr1).

The output parquet is written with row_group_size=50_000 to stay under
pyarrow's 2^31 list-element limit per row group — important for large
chromosomes (>~700k bins).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print
from rich.progress import (BarColumn, Progress, TextColumn,
                            TimeElapsedColumn, TimeRemainingColumn)

from lib.config import load_config
from lib.data_io import emb_path, write_safe_parquet


DEFAULT_CHECKPOINT_INTERVAL = 5


def get_chrom_length(fa_path: str, chrom: str) -> int:
    from pyfaidx import Fasta
    fa = Fasta(fa_path, as_raw=False, sequence_always_upper=True)
    if chrom not in fa.records:
        raise ValueError(f"{chrom} not in {fa_path}; "
                         f"first 5 chroms: {list(fa.records)[:5]}")
    return len(fa[chrom])


def make_window_starts(chrom_len: int, input_length: int,
                         stride: int) -> list[int]:
    """1-based window start positions tiling [1, chrom_len]. Last window
    is anchored to chrom_len so we don't drop the tail."""
    if chrom_len < input_length:
        raise ValueError(f"chrom too short ({chrom_len}) for window {input_length}")
    starts = list(range(1, chrom_len - input_length + 2, stride))
    if starts[-1] + input_length - 1 < chrom_len:
        starts.append(chrom_len - input_length + 1)   # tail-anchored
    return starts


def build_onehot(genome_fa_path: str, chrom: str, start_1based: int,
                  length: int) -> np.ndarray:
    from pyfaidx import Fasta
    fa = Fasta(genome_fa_path, as_raw=False, sequence_always_upper=True)
    seq = str(fa[chrom][start_1based - 1:start_1based - 1 + length]).upper()
    if len(seq) != length:
        raise ValueError(f"got {len(seq)} bp, expected {length}")
    base_to_idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    oh = np.zeros((length, 4), dtype=np.float32)
    for i, b in enumerate(seq):
        j = base_to_idx.get(b)
        if j is not None:
            oh[i, j] = 1.0
    return oh


def encode_window(model, oh: np.ndarray, organism_idx_value: int) -> np.ndarray:
    """Return the 128bp embedding (1024, 3072) for one window."""
    import torch
    x = torch.from_numpy(oh).unsqueeze(0)
    organism_idx = torch.tensor([organism_idx_value], dtype=torch.long)
    with torch.inference_mode():
        emb = model.encode(x, organism_index=organism_idx)
    return emb["embeddings_128bp"][0].cpu().numpy()  # (1024, 3072)


def update_bin_store(bin_store: dict, emb_128: np.ndarray,
                      window_start_1based: int, window_idx: int,
                      bin_resolution_bp: int) -> None:
    """For each bin in this window, keep the version with the smaller
    distance to window center (most balanced receptive field)."""
    n_bins = emb_128.shape[0]
    center_bin_idx = n_bins // 2
    for bin_idx in range(n_bins):
        bin_start = window_start_1based + bin_idx * bin_resolution_bp
        bin_end = bin_start + bin_resolution_bp - 1
        center_dist = abs(bin_idx - center_bin_idx)
        existing = bin_store.get(bin_start)
        if existing is None or center_dist < existing["center_distance"]:
            bin_store[bin_start] = {
                "start": bin_start, "end": bin_end,
                "center_distance": int(center_dist),
                "window_idx": int(window_idx),
                "embedding": emb_128[bin_idx].astype(np.float32),
            }


def bin_store_to_df(bin_store: dict, chrom: str) -> pd.DataFrame:
    rows = []
    for _, info in sorted(bin_store.items()):
        rows.append({
            "bin_id": f"{chrom}:{info['start']}-{info['end']}",
            "chrom": chrom,
            "start": info["start"], "end": info["end"],
            "center_distance": info["center_distance"],
            "window_idx": info["window_idx"],
            "embedding": info["embedding"],
        })
    return pd.DataFrame(rows)


def load_bin_store(ckpt_path: Path) -> dict:
    if not ckpt_path.exists():
        return {}
    df = pd.read_parquet(ckpt_path)
    store = {}
    for r in df.itertuples(index=False):
        store[int(r.start)] = {
            "start": int(r.start), "end": int(r.end),
            "center_distance": int(r.center_distance),
            "window_idx": int(r.window_idx),
            "embedding": np.asarray(r.embedding, dtype=np.float32),
        }
    return store


def load_done_windows(state_path: Path) -> set[int]:
    if not state_path.exists():
        return set()
    return set(json.loads(state_path.read_text()).get("done_window_indices", []))


def save_done_windows(state_path: Path, done: set[int]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"done_window_indices": sorted(done)}))
    tmp.replace(state_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true",
                    help="Wipe checkpoint and start fresh")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only N windows (for testing)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    chrom = cfg["locus"]["chrom"]
    input_length = int(cfg["input_length"])
    stride = int(cfg["tiling_stride"])
    bin_res = int(cfg["bin_resolution_bp"])
    checkpoint_interval = int(cfg.get("checkpoint_interval",
                                        DEFAULT_CHECKPOINT_INTERVAL))

    out_dir = Path(cfg["output_dir"]).resolve()
    final_path = emb_path(out_dir, chrom)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = final_path.parent / f"{chrom}_checkpoint.parquet"
    state_path = final_path.parent / f"{chrom}_state.json"

    if final_path.exists() and not args.force:
        print(f"[green]{final_path} exists. Pass --force to rerun.[/green]")
        return 0
    if args.force:
        for p in [ckpt_path, state_path, final_path]:
            if p.exists():
                p.unlink()
                print(f"[dim]wiped {p}[/dim]")

    genome_fa = Path(cfg["genome_fa"])
    if not genome_fa.exists():
        print(f"[red]genome_fa missing: {genome_fa}[/red]")
        return 2
    weights = Path(cfg["alphagenome"]["weights"])
    if not weights.exists():
        print(f"[red]AG weights missing: {weights}[/red]")
        return 2

    chrom_len = get_chrom_length(str(genome_fa), chrom)
    starts = make_window_starts(chrom_len, input_length, stride)
    print(f"[bold]{chrom} length:[/bold] {chrom_len:,} bp")
    print(f"[bold]Windows:[/bold] {len(starts)} (stride {stride}, "
          f"window {input_length})")

    if args.limit:
        starts = starts[:args.limit]
        print(f"[yellow]--limit {args.limit}; processing {len(starts)} "
              f"windows[/yellow]")

    bin_store = load_bin_store(ckpt_path)
    done_windows = load_done_windows(state_path)
    print(f"[dim]Resuming: {len(done_windows)} windows done, "
          f"{len(bin_store)} bins in store[/dim]")

    todo_indices = [i for i in range(len(starts)) if i not in done_windows]
    if not todo_indices:
        print("[green]All windows already done — assembling final output[/green]")
    else:
        try:
            from alphagenome_pytorch import AlphaGenome
        except ImportError as e:
            print(f"[red]{e}[/red]")
            return 2

        print("[dim]Loading AG model...[/dim]")
        model = AlphaGenome.from_pretrained(
            str(weights), device=cfg["alphagenome"]["device"])
        model.eval()
        organism_idx_value = int(cfg["alphagenome"]["organism_index"])

        progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        )
        try:
            with progress:
                task = progress.add_task("encoding", total=len(todo_indices))
                for n_done, w_idx in enumerate(todo_indices, start=1):
                    w_start = starts[w_idx]
                    try:
                        oh = build_onehot(str(genome_fa), chrom, w_start,
                                            input_length)
                        emb_128 = encode_window(model, oh, organism_idx_value)
                        update_bin_store(bin_store, emb_128, w_start, w_idx,
                                          bin_res)
                        done_windows.add(w_idx)
                    except Exception as e:
                        print(f"[yellow]window {w_idx} (start {w_start}) "
                              f"failed: {e}[/yellow]")

                    del oh
                    gc.collect()

                    if n_done % checkpoint_interval == 0:
                        write_safe_parquet(bin_store_to_df(bin_store, chrom),
                                            ckpt_path)
                        save_done_windows(state_path, done_windows)

                    progress.advance(task)
        except KeyboardInterrupt:
            print("\n[yellow]Interrupted. Flushing checkpoint...[/yellow]")
            write_safe_parquet(bin_store_to_df(bin_store, chrom), ckpt_path)
            save_done_windows(state_path, done_windows)
            print(f"[yellow]{len(done_windows)} / {len(starts)} windows done. "
                  f"Rerun without --force to resume.[/yellow]")
            return 130

        # Final flush
        write_safe_parquet(bin_store_to_df(bin_store, chrom), ckpt_path)
        save_done_windows(state_path, done_windows)

    # Final assembly: read checkpoint, write to final path
    final_df = pd.read_parquet(ckpt_path)
    print(f"[dim]Final bin store: {len(final_df)} unique bins[/dim]")
    if len(final_df) > 1:
        diffs = np.diff(final_df.sort_values("start")["start"].values)
        n_irreg = int((diffs != bin_res).sum())
        if n_irreg:
            print(f"[yellow]{n_irreg} bin start gaps not equal to {bin_res} bp "
                  f"— likely window boundary artifacts at chr ends[/yellow]")

    write_safe_parquet(final_df, final_path)
    sz = final_path.stat().st_size / (1024**3)
    print(f"[green]Wrote {final_path} ({len(final_df)} bins, "
          f"{sz:.2f} GB)[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
