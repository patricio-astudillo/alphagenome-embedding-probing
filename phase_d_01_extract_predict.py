#!/usr/bin/env python
"""Phase D step 1: Run AG predict() to extract per-bin DNase track values.

Mirrors 02_extract_embeddings.py but calls predict() instead of encode().
predict() computes all output heads (DNase, ATAC, ChIP, RNA, etc.); we
extract and save only the 128bp DNase track output (1024 × 384 per
window) since that's what Phase D needs. The raw output for chr22 is
~1.2 GB.

The per-bin DNase track tensor is saved alongside the embedding parquet
under <output_dir>/predict/{chrom}_dnase_128bp.parquet.

Same window-tiling and bin-selection logic as encode() — closest-to-center
bin assignment, 50% overlap, resume-safe checkpointing. The ENCODE
biosample-to-track-index mapping is also saved (next to the parquet)
based on AG's track metadata catalog.

Compute: roughly 4-5x slower than encode() per window. chr22 (~770
windows) is approximately 22 hours on CPU.

Usage:
  python phase_d_01_extract_predict.py --config configs/config_chr22.yaml
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rich import print
from rich.progress import (BarColumn, Progress, TextColumn,
                            TimeElapsedColumn, TimeRemainingColumn)

sys.path.insert(0, str(Path(__file__).parent))
from lib.config import load_config
from lib.data_io import write_safe_parquet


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
    if chrom_len < input_length:
        raise ValueError(f"chrom too short ({chrom_len}) for window {input_length}")
    starts = list(range(1, chrom_len - input_length + 2, stride))
    if starts[-1] + input_length - 1 < chrom_len:
        starts.append(chrom_len - input_length + 1)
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


def predict_window(model, oh: np.ndarray, organism_idx_value: int) -> np.ndarray:
    """Return the 128bp DNase track output (1024, 384) for one window."""
    import torch
    x = torch.from_numpy(oh).unsqueeze(0)
    organism_idx = torch.tensor([organism_idx_value], dtype=torch.long)
    with torch.inference_mode():
        out = model.predict(x, organism_index=organism_idx)
    # out is a dict mapping head name to {resolution: tensor}
    dnase_128 = out["dnase"][128][0].cpu().numpy()  # (1024, 384) fp32
    return dnase_128


def update_track_store(track_store: dict, dnase_128: np.ndarray,
                         window_start_1based: int, window_idx: int,
                         bin_resolution_bp: int) -> None:
    """For each bin in this window, keep the version with smaller distance
    to window center (mirroring encode() behavior)."""
    n_bins = dnase_128.shape[0]
    n_tracks = dnase_128.shape[1]
    center_bin_idx = n_bins // 2
    for bin_idx in range(n_bins):
        bin_start = window_start_1based + bin_idx * bin_resolution_bp
        bin_end = bin_start + bin_resolution_bp - 1
        center_dist = abs(bin_idx - center_bin_idx)
        existing = track_store.get(bin_start)
        if existing is None or center_dist < existing["center_distance"]:
            track_store[bin_start] = {
                "start": bin_start, "end": bin_end,
                "center_distance": int(center_dist),
                "window_idx": int(window_idx),
                "dnase_tracks": dnase_128[bin_idx].astype(np.float32),
            }


def track_store_to_df(track_store: dict, chrom: str) -> pd.DataFrame:
    rows = []
    for _, info in sorted(track_store.items()):
        rows.append({
            "bin_id": f"{chrom}:{info['start']}-{info['end']}",
            "chrom": chrom,
            "start": info["start"], "end": info["end"],
            "center_distance": info["center_distance"],
            "window_idx": info["window_idx"],
            "dnase_tracks": info["dnase_tracks"],
        })
    return pd.DataFrame(rows)


def load_track_store(ckpt_path: Path) -> dict:
    if not ckpt_path.exists():
        return {}
    df = pd.read_parquet(ckpt_path)
    store = {}
    for r in df.itertuples(index=False):
        store[int(r.start)] = {
            "start": int(r.start), "end": int(r.end),
            "center_distance": int(r.center_distance),
            "window_idx": int(r.window_idx),
            "dnase_tracks": np.asarray(r.dnase_tracks, dtype=np.float32),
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


def save_track_metadata(metadata_src: Path, dst_path: Path) -> None:
    """Copy pre-extracted DNase track metadata JSON next to the predict
    parquet. Pat runs phase_d_00_extract_track_metadata.py once to produce
    this file; we just stage a copy in this run's output dir for
    self-containedness.

    If the source doesn't exist, raises FileNotFoundError so the caller
    can give a clear instruction message.
    """
    import shutil
    if not metadata_src.exists():
        raise FileNotFoundError(
            f"DNase track metadata not found at {metadata_src}. "
            f"Run phase_d_00_extract_track_metadata.py first to extract "
            f"it from DeepMind's API (one-time setup)."
        )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(metadata_src, dst_path)
    print(f"[green]Copied track metadata: {dst_path}[/green]")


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

    out_dir = Path(cfg["output_dir"]).resolve() / "predict"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / f"{chrom}_dnase_128bp.parquet"
    ckpt_path = out_dir / f"{chrom}_predict_checkpoint.parquet"
    state_path = out_dir / f"{chrom}_predict_state.json"
    metadata_path = out_dir / "track_metadata_dnase.json"

    if final_path.exists() and not args.force:
        print(f"[green]{final_path} exists. Pass --force to rerun.[/green]")
        return 0
    if args.force:
        for p in [ckpt_path, state_path, final_path]:
            if p.exists():
                p.unlink()
                print(f"[dim]wiped {p}[/dim]")

    genome_fa = Path(cfg["genome_fa"])
    weights = Path(cfg["alphagenome"]["weights"])
    if not genome_fa.exists() or not weights.exists():
        print(f"[red]Missing files. genome_fa={genome_fa.exists()}, "
              f"weights={weights.exists()}[/red]")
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

    track_store = load_track_store(ckpt_path)
    done_windows = load_done_windows(state_path)
    print(f"[dim]Resuming: {len(done_windows)} windows done, "
          f"{len(track_store)} bins in store[/dim]")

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

        # Save track metadata once at startup
        if not metadata_path.exists():
            metadata_src = cfg.get("ag_track_metadata_dir")
            if not metadata_src:
                # Default location: a sibling track_metadata directory
                # under the parent of output_dir
                metadata_src = (Path(cfg["output_dir"]).resolve().parent
                                / "track_metadata")
            else:
                metadata_src = Path(metadata_src).resolve()
            try:
                save_track_metadata(
                    metadata_src / "track_metadata_dnase.json",
                    metadata_path,
                )
            except FileNotFoundError as e:
                print(f"[red]{e}[/red]")
                return 2

        progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        )
        try:
            with progress:
                task = progress.add_task("predict", total=len(todo_indices))
                for n_done, w_idx in enumerate(todo_indices, start=1):
                    w_start = starts[w_idx]
                    try:
                        oh = build_onehot(str(genome_fa), chrom, w_start,
                                            input_length)
                        dnase_128 = predict_window(model, oh,
                                                      organism_idx_value)
                        update_track_store(track_store, dnase_128, w_start,
                                            w_idx, bin_res)
                        done_windows.add(w_idx)
                    except Exception as e:
                        print(f"[yellow]window {w_idx} (start {w_start}) "
                              f"failed: {e}[/yellow]")

                    del oh
                    gc.collect()

                    if n_done % checkpoint_interval == 0:
                        write_safe_parquet(track_store_to_df(track_store, chrom),
                                            ckpt_path)
                        save_done_windows(state_path, done_windows)

                    progress.advance(task)
        except KeyboardInterrupt:
            print("\n[yellow]Interrupted. Flushing checkpoint...[/yellow]")
            write_safe_parquet(track_store_to_df(track_store, chrom), ckpt_path)
            save_done_windows(state_path, done_windows)
            print(f"[yellow]{len(done_windows)} / {len(starts)} windows done. "
                  f"Rerun without --force to resume.[/yellow]")
            return 130

        write_safe_parquet(track_store_to_df(track_store, chrom), ckpt_path)
        save_done_windows(state_path, done_windows)

    final_df = pd.read_parquet(ckpt_path)
    print(f"[dim]Final track store: {len(final_df)} unique bins[/dim]")
    write_safe_parquet(final_df, final_path)
    sz = final_path.stat().st_size / (1024**3)
    print(f"[green]Wrote {final_path} ({len(final_df)} bins, "
          f"{sz:.2f} GB)[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())