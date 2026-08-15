"""Parquet I/O helpers for embeddings, labels, and results.

The embedding parquet column `embedding` is a list<float32>[3072]. With
chr1 having ~2M bins, the total list element count exceeds pyarrow's
2^31 limit on per-row-group list values. We always write with
row_group_size=50_000 to stay safe.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


SAFE_ROW_GROUP_SIZE = 50_000


def write_safe_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a parquet with row_group_size that stays under pyarrow's
    2^31-list-element limit, even for large chromosomes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False, row_group_size=SAFE_ROW_GROUP_SIZE)
    tmp.replace(path)


def stack_emb(df: pd.DataFrame, col: str = "embedding") -> np.ndarray:
    """Stack a list-column of embeddings into a (n, d) float32 array."""
    return np.stack([np.asarray(v, dtype=np.float32) for v in df[col]])


def emb_path(out_dir: Path, chrom: str) -> Path:
    return out_dir / "embedding" / f"{chrom}_128bp_emb.parquet"


def label_path(out_dir: Path, chrom: str) -> Path:
    return out_dir / "labels" / f"{chrom}_bin_labels.parquet"


def results_path(out_dir: Path, chrom: str, suffix: str = "classifier_results"
                  ) -> Path:
    return out_dir / "results" / f"{chrom}_{suffix}.json"


def load_chrom_data(out_dir: Path, chrom: str
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load this chrom's embeddings and labels parquets, do an inner join
    on bin_id, drop duplicate columns. Returns (joined_df, label_only_df).

    Most callers want the joined frame; some (e.g. cross-chromosome) only
    want the embeddings + a few label columns.
    """
    ep = emb_path(out_dir, chrom)
    lp = label_path(out_dir, chrom)
    for p in [ep, lp]:
        if not p.exists():
            raise FileNotFoundError(f"{p} missing")
    emb_df = pd.read_parquet(ep)
    label_df = pd.read_parquet(lp)
    joined = emb_df.merge(
        label_df.drop(columns=["chrom", "start", "end"]),
        on="bin_id", how="inner",
    )
    return joined, label_df


def load_within_results(out_dir: Path, chrom: str,
                          suffix: str = "classifier_results") -> Optional[dict]:
    """Read step 4's within-chromosome results JSON if it exists."""
    p = results_path(out_dir, chrom, suffix)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def write_results(out_dir: Path, chrom: str, results: dict,
                   suffix: str = "classifier_results") -> Path:
    """Write a results JSON next to the other per-chromosome outputs."""
    p = results_path(out_dir, chrom, suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2))
    return p
