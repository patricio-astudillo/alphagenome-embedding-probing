#!/usr/bin/env python
"""Step 4: Train and evaluate a tissue classifier on AG embeddings.

The CV harness is shared (lib/classify.py); the only thing that varies
between analyses is *what we're classifying*. Pass `--task` to switch:

  --task cardiac_vs_noncardiac    (default) original step-4 task:
                                  cardiac_consistent vs noncardiac_only
  --task cardiac_vs_skm           strict striated-muscle test:
                                  any-cardiac-only vs skeletal-muscle-only
                                  (shared bins excluded)
  --task <tissue>_vs_other        specificity test: <tissue>-only vs
                                  any-other-biosample-only. Examples:
                                  liver_vs_other, kidney_vs_other,
                                  heart_left_ventricle_vs_other

Methodological controls (run for every task):
  - Coordinate-blocked CV (n_blocks contiguous spatial chunks)
  - Shuffled-labels control: label-permuted train, real test
  - Held-out cardiac biosample evaluation (cardiac_vs_noncardiac task only)

Output: <output_dir>/results/<chrom>_<task_name>.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print
from rich.table import Table

from lib.classify import assign_blocks, evaluate_one_fold, fold_specs
from lib.config import load_config
from lib.data_io import load_chrom_data, stack_emb, write_results
from lib.tasks import TaskSpec, build_task


def held_out_biosample_eval(
    fold_result: dict, df_class: pd.DataFrame,
    cardiac_train_names: list[str], cardiac_heldout_names: list[str],
) -> dict:
    """Evaluate the trained classifier on bins that are in held-out cardiac
    biosample peaks but NOT in any training cardiac biosample peak."""
    if not cardiac_heldout_names:
        return {"n_held_bins": 0,
                "frac_predicted_cardiac": float("nan"),
                "mean_score": float("nan")}

    test_idx = fold_result["test_idx"]
    test_df = df_class.iloc[test_idx]

    held_in = np.zeros(len(test_df), dtype=bool)
    for n in cardiac_heldout_names:
        col = f"{n}_in_peak"
        if col in test_df.columns:
            held_in |= test_df[col].values
    train_in = np.zeros(len(test_df), dtype=bool)
    for n in cardiac_train_names:
        col = f"{n}_in_peak"
        if col in test_df.columns:
            train_in |= test_df[col].values

    held_only = held_in & ~train_in
    if held_only.sum() == 0:
        return {"n_held_bins": 0,
                "frac_predicted_cardiac": float("nan"),
                "mean_score": float("nan")}
    return {
        "n_held_bins": int(held_only.sum()),
        "frac_predicted_cardiac": float(fold_result["pred"][held_only].mean()),
        "mean_score": float(fold_result["score"][held_only].mean()),
    }


def run_cv(df_class: pd.DataFrame, X: np.ndarray, y: np.ndarray,
            cls_cfg: dict, do_shuffled: bool,
            do_holdout: bool, cardiac_train_names: list[str],
            cardiac_heldout_names: list[str]) -> dict:
    n_blocks = int(cls_cfg["n_blocks"])
    cv_test_blocks = int(cls_cfg["cv_test_blocks"])
    cv_n_folds = int(cls_cfg["cv_n_folds"])
    rs = int(cls_cfg["random_state"])
    C = float(cls_cfg["C"])
    cw = cls_cfg["class_weight"]

    blocks = assign_blocks(df_class["start"].values, n_blocks)
    folds = fold_specs(n_blocks, cv_test_blocks, cv_n_folds, rs)

    real_results, shuf_results, held_results = [], [], []

    print(f"\n[bold]Running {cv_n_folds}-fold coord-blocked CV "
          f"({n_blocks} blocks, {cv_test_blocks} test/fold)...[/bold]")
    for f_idx, (train_b, test_b) in enumerate(folds):
        r = evaluate_one_fold(X, y, blocks, train_b, test_b, C, cw, rs,
                                keep_model=do_holdout)
        r["fold"] = f_idx
        real_results.append(r)

        if do_holdout:
            ho = held_out_biosample_eval(r, df_class, cardiac_train_names,
                                           cardiac_heldout_names)
            ho["fold"] = f_idx
            held_results.append(ho)

        if do_shuffled:
            s = evaluate_one_fold(X, y, blocks, train_b, test_b, C, cw, rs,
                                    shuffle_labels=True)
            s["fold"] = f_idx
            shuf_results.append(s)

        msg = f"  fold {f_idx}: real AUROC={r['auroc']:.3f}"
        if shuf_results:
            msg += f", shuffled AUROC={shuf_results[-1]['auroc']:.3f}"
        if held_results and not np.isnan(held_results[-1]['frac_predicted_cardiac']):
            msg += (f", held-out frac_cardiac="
                    f"{held_results[-1]['frac_predicted_cardiac']:.3f}")
        print(msg)

    return {"real": real_results, "shuffled": shuf_results,
             "held_out": held_results}


def print_summary(results: dict) -> None:
    real_aurocs = [r["auroc"] for r in results["real"] if not np.isnan(r["auroc"])]
    shuf_aurocs = [r["auroc"] for r in results["shuffled"]
                   if not np.isnan(r["auroc"])]
    held_fracs = [h["frac_predicted_cardiac"] for h in results["held_out"]
                   if not np.isnan(h.get("frac_predicted_cardiac", float("nan")))]

    tbl = Table(title="Cross-validated results")
    for c in ["metric", "mean", "std", "min", "max", "n_folds"]:
        tbl.add_column(c)
    for label, vals in [
        ("real labels AUROC", real_aurocs),
        ("shuffled labels AUROC", shuf_aurocs),
        ("held-out biosample fraction predicted cardiac", held_fracs),
    ]:
        if vals:
            tbl.add_row(label, f"{np.mean(vals):.3f}", f"{np.std(vals):.3f}",
                        f"{np.min(vals):.3f}", f"{np.max(vals):.3f}",
                        str(len(vals)))
    print(tbl)

    print("\n[bold]Verdict:[/bold]")
    if real_aurocs and shuf_aurocs:
        delta = np.mean(real_aurocs) - np.mean(shuf_aurocs)
        if delta < 0.05:
            print("[red]NULL: real-labels AUROC ≈ shuffled. The classifier "
                  "learned no signal beyond what spatial structure or class "
                  "imbalance alone provides.[/red]")
        elif delta > 0.20:
            print(f"[green]STRONG SIGNAL: real exceeds shuffled by "
                  f"{delta:.3f}.[/green]")
        else:
            print(f"[yellow]MODERATE: real exceeds shuffled by {delta:.3f}. "
                  f"Inspect held-out biosample generalization.[/yellow]")

    if held_fracs:
        m = np.mean(held_fracs)
        if m > 0.6:
            print(f"[green]Held-out biosample generalization: {m:.3f} "
                  f"(>0.6 = real cross-biosample signal)[/green]")
        elif m > 0.4:
            print(f"[yellow]Held-out biosample generalization: {m:.3f} "
                  f"(weak; classifier may be partly biosample-specific)[/yellow]")
        else:
            print(f"[red]Held-out biosample generalization: {m:.3f} "
                  f"(low; tissue-general signal not learned)[/red]")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", default=None,
                    help="Task name. Default uses config's `task` setting "
                         "(usually 'cardiac_vs_noncardiac').")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"]).resolve()
    chrom = cfg["locus"]["chrom"]
    task_name = args.task or cfg.get("task", "cardiac_vs_noncardiac")

    print(f"[bold]Task:[/bold] {task_name}")
    print("[dim]Loading embedding + labels...[/dim]")
    df, _ = load_chrom_data(out_dir, chrom)
    print(f"[dim]Joined: {len(df)} bins[/dim]")

    spec: TaskSpec = build_task(df, cfg, task_name=task_name)
    print(f"[bold]{spec.description}[/bold]")
    print(f"  positive: {spec.n_pos}  negative: {spec.n_neg}  "
          f"dropped: {spec.n_dropped}")
    if spec.extra:
        for k, v in spec.extra.items():
            print(f"  {k}: {v}")

    if spec.n_pos < 50 or spec.n_neg < 50:
        print(f"[red]Too few discriminative bins (n_pos={spec.n_pos}, "
              f"n_neg={spec.n_neg}) — can't train.[/red]")
        return 1

    df_class = df.iloc[np.where(spec.keep_mask)[0]].reset_index(drop=True)
    X = stack_emb(df_class)
    y = spec.y[spec.keep_mask].astype(int)

    cardiac_train_names = [b["name"] for b in cfg["encode"]["cardiac_biosamples"]
                             if b.get("role") != "heldout"]
    cardiac_heldout_names = [b["name"] for b in cfg["encode"]["cardiac_biosamples"]
                               if b.get("role") == "heldout"]

    do_shuffled = bool(cfg.get("shuffled_control", True))
    # Held-out biosample eval is cardiac-specific by design
    do_holdout = (task_name == "cardiac_vs_noncardiac")

    results = run_cv(df_class, X, y, cfg["classifier"], do_shuffled,
                       do_holdout, cardiac_train_names, cardiac_heldout_names)
    print_summary(results)

    summary = {
        "task": task_name,
        "task_description": spec.description,
        "chromosome": chrom,
        "n_classifier_bins": int(spec.keep_mask.sum()),
        "n_pos": spec.n_pos,
        "n_neg": spec.n_neg,
        **{f"task_{k}": v for k, v in spec.extra.items()},
        "real_aurocs": [r["auroc"] for r in results["real"]
                          if not np.isnan(r["auroc"])],
        "shuffled_aurocs": [r["auroc"] for r in results["shuffled"]
                              if not np.isnan(r["auroc"])],
        "held_out_fracs": [h["frac_predicted_cardiac"] for h in results["held_out"]
                            if not np.isnan(h.get("frac_predicted_cardiac",
                                                  float("nan")))],
        "n_blocks": int(cfg["classifier"]["n_blocks"]),
        "cv_test_blocks": int(cfg["classifier"]["cv_test_blocks"]),
        "cv_n_folds": int(cfg["classifier"]["cv_n_folds"]),
    }

    # File naming: cardiac_vs_noncardiac uses the legacy filename
    # (chr22_classifier_results.json) for backward compat; other tasks
    # get their own.
    if task_name == "cardiac_vs_noncardiac":
        suffix = "classifier_results"
    else:
        suffix = task_name
    out_path = write_results(out_dir, chrom, summary, suffix=suffix)
    print(f"\n[green]Wrote {out_path}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
