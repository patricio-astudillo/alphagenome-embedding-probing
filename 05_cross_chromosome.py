#!/usr/bin/env python
"""Step 5: Cross-chromosome validation, generalized to N chromosomes and
configurable tasks.

For each pair (A, B) of chromosomes, trains a classifier on A's task set
and evaluates on B's. Also runs shuffled-labels controls.

Reads each chromosome's within-chromosome AUROCs from results JSON for
context.

Usage:
  python 05_cross_chromosome.py --configs configs/config_chr22.yaml configs/config_chr11.yaml configs/config_chr1.yaml
  python 05_cross_chromosome.py --configs configs/*.yaml --task cardiac_vs_skm
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print
from rich.table import Table

from lib.classify import evaluate_cross
from lib.config import load_config
from lib.data_io import load_chrom_data, load_within_results, stack_emb
from lib.tasks import TaskSpec, build_task


def load_task_data(out_dir: Path, chrom: str, cfg: dict, task_name: str
                     ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, TaskSpec]:
    """Load this chrom's data and apply the task's keep_mask."""
    df, _ = load_chrom_data(out_dir, chrom)
    spec = build_task(df, cfg, task_name=task_name)
    if spec.n_pos < 50 or spec.n_neg < 50:
        raise ValueError(
            f"{chrom}: too few discriminative bins for task {task_name} "
            f"(n_pos={spec.n_pos}, n_neg={spec.n_neg})")
    df_class = df.iloc[np.where(spec.keep_mask)[0]].reset_index(drop=True)
    X = stack_emb(df_class)
    y = spec.y[spec.keep_mask].astype(int)
    return df_class, X, y, spec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--task", default=None,
                    help="Task to evaluate. Default uses configs' `task` "
                         "setting (usually 'cardiac_vs_noncardiac').")
    args = ap.parse_args()

    if len(args.configs) < 2:
        print("[red]Need at least 2 configs.[/red]")
        return 2

    chrom_data = {}
    cls_cfg = None
    task_name = args.task

    for cfg_path in args.configs:
        cfg = load_config(cfg_path)
        chrom = cfg["locus"]["chrom"]
        out_dir = Path(cfg["output_dir"]).resolve()
        if task_name is None:
            task_name = cfg.get("task", "cardiac_vs_noncardiac")
        print(f"[bold]Loading {chrom} from {out_dir}...[/bold]")
        try:
            df_class, X, y, spec = load_task_data(out_dir, chrom, cfg, task_name)
        except (FileNotFoundError, ValueError) as e:
            print(f"[red]  {e}[/red]")
            return 2
        print(f"  {chrom}: {len(df_class)} bins ({spec.n_pos} positive, "
              f"{spec.n_neg} negative)")
        chrom_data[chrom] = {"df": df_class, "X": X, "y": y, "out_dir": out_dir,
                              "spec": spec}
        if cls_cfg is None:
            cls_cfg = cfg["classifier"]

    rs = int(cls_cfg["random_state"])
    C = float(cls_cfg["C"])
    cw = cls_cfg["class_weight"]

    chroms = list(chrom_data.keys())
    pairs = [(a, b) for a, b in itertools.product(chroms, chroms) if a != b]

    print(f"\n[bold]Task:[/bold] {task_name}")
    print(f"[bold]Running {len(pairs)} cross-chromosome evaluations...[/bold]")
    results = {}
    for a, b in pairs:
        X_tr, y_tr = chrom_data[a]["X"], chrom_data[a]["y"]
        X_te, y_te = chrom_data[b]["X"], chrom_data[b]["y"]
        real = evaluate_cross(X_tr, y_tr, X_te, y_te, C, cw, rs)
        shuf = evaluate_cross(X_tr, y_tr, X_te, y_te, C, cw, rs,
                                shuffle_labels=True)
        label = f"{a}_to_{b}"
        results[label] = {"real": real, "shuffled": shuf, "train": a, "test": b}
        print(f"  {label}: real AUROC={real['auroc']:.3f}, "
              f"shuffled AUROC={shuf['auroc']:.3f}, "
              f"n_train={real['n_train']}, n_test={real['n_test']}")

    tbl = Table(title="Cross- and within-chromosome generalization summary")
    for col in ["evaluation", "real AUROC", "shuffled AUROC", "delta",
                "n_train", "n_test"]:
        tbl.add_column(col)

    for label, info in results.items():
        r, s = info["real"], info["shuffled"]
        delta = r["auroc"] - s["auroc"]
        tbl.add_row(label, f"{r['auroc']:.3f}", f"{s['auroc']:.3f}",
                    f"{delta:+.3f}", str(r["n_train"]), str(r["n_test"]))

    # Within-chrom rows from existing results JSON
    within_summary = {}
    suffix = ("classifier_results" if task_name == "cardiac_vs_noncardiac"
              else task_name)
    for chrom, info in chrom_data.items():
        within = load_within_results(info["out_dir"], chrom, suffix=suffix)
        if within and within.get("real_aurocs"):
            real_mean = float(np.mean(within["real_aurocs"]))
            shuf_mean = float(np.mean(within["shuffled_aurocs"]))
            within_summary[chrom] = {"real_mean": real_mean,
                                      "shuf_mean": shuf_mean}
            tbl.add_row(f"within-{chrom} (5-fold mean)",
                        f"{real_mean:.3f}", f"{shuf_mean:.3f}",
                        f"{real_mean - shuf_mean:+.3f}", "-", "-")
        else:
            tbl.add_row(f"within-{chrom} (5-fold mean)",
                        "missing", "missing", "missing", "-", "-")
    print(tbl)

    # Verdict
    cross_real = [info["real"]["auroc"] for info in results.values()]
    cross_shuf = [info["shuffled"]["auroc"] for info in results.values()]
    cross_real_mean = float(np.mean(cross_real))
    cross_shuf_mean = float(np.mean(cross_shuf))
    cross_delta = cross_real_mean - cross_shuf_mean

    print("\n[bold]Verdict:[/bold]")
    if cross_delta < 0.05:
        print("[red]NULL: Cross-chromosome AUROC at chance.[/red]")
    elif cross_delta > 0.20:
        print(f"[green]GENERALIZES: cross exceeds shuffled by "
              f"{cross_delta:.3f}.[/green]")
    else:
        print(f"[yellow]PARTIAL: cross delta {cross_delta:.3f}.[/yellow]")

    if len(within_summary) >= 2:
        within_avg = float(np.mean([w["real_mean"]
                                      for w in within_summary.values()]))
        gap = within_avg - cross_real_mean
        print(f"\n[dim]Within avg: {within_avg:.3f}, "
              f"cross avg: {cross_real_mean:.3f}, gap: {gap:+.3f}[/dim]")

    primary_out = list(chrom_data.values())[0]["out_dir"]
    out_name = f"cross_chromosome_{len(chroms)}way"
    if task_name != "cardiac_vs_noncardiac":
        out_name += f"_{task_name}"
    out_path = primary_out / "results" / f"{out_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"task": task_name, "chroms": chroms, "pair_results": results,
         "within_summary": within_summary},
        indent=2))
    print(f"\n[green]Wrote {out_path}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
