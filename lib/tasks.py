"""Task definitions for tissue classification.

A "task" specifies, given the full label dataframe (one row per bin, one
column per biosample's _in_peak boolean, plus aggregated columns from step
3), which bins are the positive class, which are the negative class, and
which to drop. This separates "what we're classifying" from "the CV harness
that runs on (X, y)".

Each task returns a `TaskSpec`:
  - name: short identifier for output files
  - description: human-readable
  - keep_mask: bool array, True for bins to include in the classifier set
  - y: int array of 0/1 labels (1 = positive class), only meaningful where
       keep_mask is True

Built-in tasks
--------------
  cardiac_vs_noncardiac:  cardiac_consistent (pos) vs noncardiac_only (neg)
                          (the original step-4 task)
  cardiac_vs_skm:         any-cardiac-not-skm (pos) vs skm-not-cardiac (neg)
                          (the strict striated-muscle test from step 4b)
  tissue_vs_other:        a generic single-tissue specificity test, takes
                          a tissue name and treats that as positive,
                          all other non-positive biosamples as negative
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TaskSpec:
    name: str
    description: str
    keep_mask: np.ndarray   # bool, length = n_bins in label_df
    y: np.ndarray           # int 0/1, length = n_bins, only meaningful where keep_mask
    n_pos: int
    n_neg: int
    n_dropped: int
    extra: dict             # task-specific metadata (e.g. n_shared_excluded)


def _all_cardiac_in_peak(df: pd.DataFrame, cardiac_names: list[str]
                          ) -> np.ndarray:
    out = np.zeros(len(df), dtype=bool)
    for n in cardiac_names:
        col = f"{n}_in_peak"
        if col in df.columns:
            out |= df[col].values
    return out


def _all_in_peak(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    return _all_cardiac_in_peak(df, names)   # same logic; alias for clarity


def task_cardiac_vs_noncardiac(df: pd.DataFrame, cfg: dict) -> TaskSpec:
    """Original step-4 task. Uses the precomputed cardiac_consistent and
    noncardiac_only columns from step 3."""
    keep = (df["cardiac_consistent"] | df["noncardiac_only"]).values
    y = df["cardiac_consistent"].values.astype(int)
    n_pos = int(y[keep].sum())
    n_neg = int((y[keep] == 0).sum())
    return TaskSpec(
        name="cardiac_vs_noncardiac",
        description="cardiac_consistent vs noncardiac_only",
        keep_mask=keep,
        y=y,
        n_pos=n_pos,
        n_neg=n_neg,
        n_dropped=int((~keep).sum()),
        extra={},
    )


def task_cardiac_vs_skm(df: pd.DataFrame, cfg: dict) -> TaskSpec:
    """Step-4b task. Cardiac-only-NOT-SKM (any cardiac biosample, not in
    skeletal_muscle peaks) vs SKM-only-NOT-cardiac. Bins in both are
    dropped (genuine striated-muscle-shared chromatin).
    """
    cardiac_names = [b["name"] for b in cfg["encode"]["cardiac_biosamples"]]
    skm_col = "skeletal_muscle_in_peak"
    if skm_col not in df.columns:
        raise ValueError(f"{skm_col} missing — did step 3 run with the "
                         f"current config?")
    cardiac_in_peak = _all_cardiac_in_peak(df, cardiac_names)
    skm_in_peak = df[skm_col].values

    cardiac_only = cardiac_in_peak & ~skm_in_peak
    skm_only = skm_in_peak & ~cardiac_in_peak
    keep = cardiac_only | skm_only
    y = cardiac_only.astype(int)
    n_shared = int((cardiac_in_peak & skm_in_peak).sum())
    return TaskSpec(
        name="cardiac_vs_skm",
        description="any-cardiac-only vs skeletal-muscle-only "
                    "(shared bins excluded)",
        keep_mask=keep,
        y=y,
        n_pos=int(cardiac_only.sum()),
        n_neg=int(skm_only.sum()),
        n_dropped=int((~keep).sum()),
        extra={"n_shared_excluded": n_shared},
    )


def task_tissue_vs_other(df: pd.DataFrame, cfg: dict,
                          positive_tissue: str) -> TaskSpec:
    """Generic specificity test: positive_tissue vs all OTHER biosamples in
    the config. Bins in both positive_tissue AND any other biosample are
    DROPPED to make the discrimination strict.

    Used for Phase B: kidney_vs_other, liver_vs_other, etc.
    Symmetric to cardiac_vs_skm but for any tissue.
    """
    pos_col = f"{positive_tissue}_in_peak"
    if pos_col not in df.columns:
        raise ValueError(f"{pos_col} missing — biosample '{positive_tissue}' "
                         f"isn't in the labels parquet")

    # Other biosamples: every cardiac + every noncardiac except positive_tissue.
    all_names = [b["name"] for b in cfg["encode"]["cardiac_biosamples"]] + \
                [b["name"] for b in cfg["encode"]["noncardiac_biosamples"]]
    other_names = [n for n in all_names if n != positive_tissue]

    pos_in_peak = df[pos_col].values
    other_in_peak = _all_in_peak(df, other_names)

    pos_only = pos_in_peak & ~other_in_peak
    other_only = other_in_peak & ~pos_in_peak
    keep = pos_only | other_only
    y = pos_only.astype(int)
    n_shared = int((pos_in_peak & other_in_peak).sum())
    return TaskSpec(
        name=f"{positive_tissue}_vs_other",
        description=f"{positive_tissue}-only vs any-other-biosample-only",
        keep_mask=keep,
        y=y,
        n_pos=int(pos_only.sum()),
        n_neg=int(other_only.sum()),
        n_dropped=int((~keep).sum()),
        extra={"positive_tissue": positive_tissue, "n_shared_excluded": n_shared,
               "other_biosamples": other_names},
    )


# ----------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------

def build_task(df: pd.DataFrame, cfg: dict, task_name: str = None,
                **task_kwargs) -> TaskSpec:
    """Construct a TaskSpec by name. The task_name can be:
      - 'cardiac_vs_noncardiac' (default)
      - 'cardiac_vs_skm'
      - '<tissue>_vs_other' where <tissue> matches a biosample name
    """
    task_name = task_name or "cardiac_vs_noncardiac"
    if task_name == "cardiac_vs_noncardiac":
        return task_cardiac_vs_noncardiac(df, cfg)
    if task_name == "cardiac_vs_skm":
        return task_cardiac_vs_skm(df, cfg)
    if task_name.endswith("_vs_other"):
        tissue = task_name[: -len("_vs_other")]
        return task_tissue_vs_other(df, cfg, positive_tissue=tissue)
    raise ValueError(f"Unknown task: {task_name!r}")
