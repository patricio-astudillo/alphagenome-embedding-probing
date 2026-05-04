#!/usr/bin/env python
"""Phase B / Q3 — feature importance analysis.

Three sub-analyses, each shedding light on what the embedding encodes:

  1. TOP-K DIM OVERLAP across chromosomes
     For each chromosome, train the cardiac_vs_noncardiac classifier on
     ALL data (no CV split here — we want stable coefficients), extract
     the |coef| ranking of the 3072 dims, and compute pairwise Jaccard
     overlap of the top-K dim sets across chromosomes.

  2. ABLATION / SATURATION CURVE
     For each chromosome, identify top-K dims by |coef| from that
     chromosome's own probe. Zero out those dims in the embedding and
     retrain. Report AUROC vs K. PATCH: was chr22-only; now per-chrom.

  3. SHUFFLED-LABEL DIM RANKING (sanity check)
     Train on shuffled labels, get coef vector. Compare top-K to real
     top-K. They should be uncorrelated.

Output: <chr22 output_dir>/results/phase_b_q3_feature_importance.json
        plus tables printed to stdout.

Output shape for analysis_2_ablation has been extended:
  - Top-level keys "0", "10", ..., "1000" (legacy chr22-only ablation,
    kept for backward compatibility with old figure scripts)
  - New "per_chrom" block: {chrom: {K: {mean, std, delta, n_folds}}}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from lib.classify import assign_blocks, fold_specs, evaluate_one_fold
from lib.config import load_config
from lib.data_io import load_chrom_data, stack_emb
from lib.tasks import build_task


DEFAULT_CONFIGS = [
    "configs/config_chr22.yaml",
    "configs/config_chr11.yaml",
    "configs/config_chr1.yaml",
]
TOP_K_VALUES = [10, 25, 50, 100, 250, 500, 1000]


def fit_full_classifier(X: np.ndarray, y: np.ndarray, C: float,
                         class_weight: str, random_state: int):
    """Train a logistic regression on all (X, y), return (model, scaler)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight=class_weight,
                              random_state=random_state, solver="lbfgs")
    clf.fit(scaler.transform(X), y)
    return clf, scaler


def get_coef_ranking(clf) -> np.ndarray:
    coef = clf.coef_.ravel()
    return np.argsort(-np.abs(coef))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def expected_jaccard_random(k: int, n_total: int) -> float:
    if n_total == 0:
        return 0.0
    expected_intersect = (k * k) / n_total
    expected_union = 2 * k - expected_intersect
    return expected_intersect / expected_union if expected_union > 0 else 0.0


def analysis_1_dim_overlap(per_chrom: dict, n_total_dims: int) -> dict:
    chroms = list(per_chrom.keys())
    pairs = [(a, b) for i, a in enumerate(chroms) for b in chroms[i+1:]]

    results = {}
    tbl = Table(title="Top-K dim Jaccard overlap across chromosomes")
    tbl.add_column("K")
    tbl.add_column("expected\nrandom")
    for a, b in pairs:
        tbl.add_column(f"{a} ∩ {b}")

    for k in TOP_K_VALUES:
        if k > n_total_dims:
            continue
        random_baseline = expected_jaccard_random(k, n_total_dims)
        row = [str(k), f"{random_baseline:.3f}"]
        for a, b in pairs:
            top_a = set(per_chrom[a]["coef_ranking"][:k].tolist())
            top_b = set(per_chrom[b]["coef_ranking"][:k].tolist())
            j = jaccard(top_a, top_b)
            row.append(f"{j:.3f}")
            results[f"K={k}/{a}∩{b}"] = {"jaccard": j,
                                           "random": random_baseline,
                                           "fold_above_random": j / max(random_baseline, 1e-9)}
        tbl.add_row(*row)

    print(tbl)
    return results


def run_ablation_one_chrom(X: np.ndarray, y: np.ndarray,
                              coef_ranking: np.ndarray, df_class: pd.DataFrame,
                              cls_cfg: dict, ks: list[int],
                              chrom_label: str = "") -> dict:
    """Ablation for a single chromosome. Returns {K: {mean, std, delta, n_folds}}."""
    n_blocks = int(cls_cfg["n_blocks"])
    cv_test_blocks = int(cls_cfg["cv_test_blocks"])
    cv_n_folds = int(cls_cfg["cv_n_folds"])
    rs = int(cls_cfg["random_state"])
    C = float(cls_cfg["C"])
    cw = cls_cfg["class_weight"]

    blocks = assign_blocks(df_class["start"].values, n_blocks)
    folds = fold_specs(n_blocks, cv_test_blocks, cv_n_folds, rs)

    results = {}
    tbl = Table(title=f"Ablation: AUROC after zeroing top-K dims ({chrom_label})")
    tbl.add_column("K dropped")
    tbl.add_column("mean AUROC")
    tbl.add_column("std")
    tbl.add_column("Δ vs baseline")

    # Baseline (K=0)
    aurocs = []
    for tr_b, te_b in folds:
        r = evaluate_one_fold(X, y, blocks, tr_b, te_b, C, cw, rs)
        if not np.isnan(r["auroc"]):
            aurocs.append(r["auroc"])
    baseline_auroc = float(np.mean(aurocs))
    baseline_std = float(np.std(aurocs))
    tbl.add_row("0", f"{baseline_auroc:.3f}", f"{baseline_std:.3f}", "+0.000")
    results[0] = {"mean": baseline_auroc, "std": baseline_std,
                  "delta": 0.0, "n_folds": len(aurocs)}

    for k in ks:
        if k >= X.shape[1]:
            continue
        X_ablated = X.copy()
        X_ablated[:, coef_ranking[:k]] = 0.0
        aurocs = []
        for tr_b, te_b in folds:
            r = evaluate_one_fold(X_ablated, y, blocks, tr_b, te_b,
                                    C, cw, rs)
            if not np.isnan(r["auroc"]):
                aurocs.append(r["auroc"])
        mean_a = float(np.mean(aurocs))
        std_a = float(np.std(aurocs))
        delta = mean_a - baseline_auroc
        tbl.add_row(str(k), f"{mean_a:.3f}", f"{std_a:.3f}",
                    f"{delta:+.3f}")
        results[k] = {"mean": mean_a, "std": std_a, "delta": delta,
                       "n_folds": len(aurocs)}

    print(tbl)
    return results


def analysis_3_shuffle_overlap(per_chrom: dict, n_total_dims: int,
                                 shuffled_per_chrom: dict, k: int = 50) -> dict:
    tbl = Table(title=f"Top-{k} dim overlap: real vs shuffled labels")
    tbl.add_column("chrom")
    tbl.add_column("Jaccard\n(real ∩ shuf)")
    tbl.add_column("expected\nrandom")
    tbl.add_column("status")

    expected = expected_jaccard_random(k, n_total_dims)
    results = {}
    for chrom in per_chrom:
        real_top = set(per_chrom[chrom]["coef_ranking"][:k].tolist())
        shuf_top = set(shuffled_per_chrom[chrom]["coef_ranking"][:k].tolist())
        j = jaccard(real_top, shuf_top)
        results[chrom] = {"jaccard": j, "random": expected,
                           "ratio": j / max(expected, 1e-9)}
        if j < expected * 2:
            status = "[green]random-ish[/green]"
        elif j < expected * 5:
            status = "[yellow]some overlap[/yellow]"
        else:
            status = "[red]high overlap (concerning)[/red]"
        tbl.add_row(chrom, f"{j:.3f}", f"{expected:.3f}", status)
    print(tbl)
    print("[dim]  random-ish = good (real signal is independent of shuffle artifacts)[/dim]")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--task", default="cardiac_vs_noncardiac")
    ap.add_argument("--summary-out", default=None)
    ap.add_argument("--ablation-chroms", nargs="+", default=None,
                    help="Subset of chroms to ablate. Default: all configs' chroms.")
    args = ap.parse_args()

    here = Path(__file__).parent
    config_paths = [(here / c).resolve() if not Path(c).is_absolute() else Path(c)
                    for c in args.configs]
    for p in config_paths:
        if not p.exists():
            print(f"[red]Config missing: {p}[/red]")
            return 2

    per_chrom = {}
    shuffled_per_chrom = {}
    cls_cfg = None

    for cp in config_paths:
        cfg = load_config(cp)
        chrom = cfg["locus"]["chrom"]
        out_dir = Path(cfg["output_dir"]).resolve()
        if cls_cfg is None:
            cls_cfg = cfg["classifier"]
        rs = int(cls_cfg["random_state"])
        C = float(cls_cfg["C"])
        cw = cls_cfg["class_weight"]

        print(f"[bold]Loading {chrom}...[/bold]")
        df, _ = load_chrom_data(out_dir, chrom)
        spec = build_task(df, cfg, args.task)
        df_class = df.iloc[np.where(spec.keep_mask)[0]].reset_index(drop=True)
        X = stack_emb(df_class)
        y = spec.y[spec.keep_mask].astype(int)
        print(f"  {len(df_class)} bins, {spec.n_pos} pos, {spec.n_neg} neg, "
              f"X.nbytes = {X.nbytes / 1e9:.2f} GB")

        clf, _ = fit_full_classifier(X, y, C, cw, rs)
        ranking = get_coef_ranking(clf)

        rng = np.random.default_rng(rs)
        y_shuf = rng.permutation(y)
        clf_shuf, _ = fit_full_classifier(X, y_shuf, C, cw, rs)
        shuf_ranking = get_coef_ranking(clf_shuf)

        per_chrom[chrom] = {
            "coef_ranking": ranking,
            "n_total_dims": X.shape[1],
            "X": X, "y": y, "df_class": df_class,
            "n_pos": spec.n_pos, "n_neg": spec.n_neg,
        }
        shuffled_per_chrom[chrom] = {"coef_ranking": shuf_ranking}

    n_dims = next(iter(per_chrom.values()))["n_total_dims"]
    print(f"\n[dim]Embedding dim: {n_dims}[/dim]\n")

    # ---- Analysis 1: top-K dim overlap across chromosomes ----
    print("[bold]Analysis 1: Top-K dim overlap across chromosomes[/bold]\n")
    a1 = analysis_1_dim_overlap(per_chrom, n_dims)

    # ---- Analysis 2: per-chrom ablation curves ----
    ablation_chroms = (args.ablation_chroms if args.ablation_chroms
                        else list(per_chrom.keys()))
    print(f"\n[bold]Analysis 2: Per-chrom ablation curves "
          f"(chroms: {ablation_chroms})[/bold]\n")

    a2_per_chrom = {}
    for chrom in ablation_chroms:
        if chrom not in per_chrom:
            print(f"[yellow]Skipping {chrom} (not loaded)[/yellow]")
            continue
        result = run_ablation_one_chrom(
            per_chrom[chrom]["X"],
            per_chrom[chrom]["y"],
            per_chrom[chrom]["coef_ranking"],
            per_chrom[chrom]["df_class"],
            cls_cfg,
            TOP_K_VALUES,
            chrom_label=chrom,
        )
        a2_per_chrom[chrom] = result

        # Verdict per chrom
        drop_at_50 = result.get(50, {}).get("delta", 0)
        if drop_at_50 < -0.05:
            verdict = f"CONCENTRATED ({chrom}: top-50 worth Δ {drop_at_50:.3f})"
            color = "green"
        elif drop_at_50 < -0.02:
            verdict = f"MODERATELY CONCENTRATED ({chrom}: top-50 worth Δ {drop_at_50:.3f})"
            color = "yellow"
        else:
            verdict = f"DISTRIBUTED ({chrom}: top-50 worth Δ {drop_at_50:.3f})"
            color = "yellow"
        print(f"[{color}]  {verdict}[/{color}]")

    # ---- Analysis 3: real vs shuffled top-K overlap ----
    print(f"\n[bold]Analysis 3: Real vs shuffled top-K dim overlap[/bold]\n")
    a3 = analysis_3_shuffle_overlap(per_chrom, n_dims, shuffled_per_chrom, k=50)

    # ---- Save ----
    out_path = (Path(args.summary_out) if args.summary_out
                else Path(load_config(config_paths[0])["output_dir"]).resolve()
                     / "results" / "phase_b_q3_feature_importance.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Build analysis_2 output: backward-compat top-level chr22 fields PLUS
    # nested per-chrom block.
    a2_top_level = {}
    primary_chrom = list(per_chrom.keys())[0]  # chr22 in the default config order
    if primary_chrom in a2_per_chrom:
        a2_top_level = {str(k): v for k, v in a2_per_chrom[primary_chrom].items()}

    a2_output = dict(a2_top_level)  # legacy compat
    a2_output["per_chrom"] = {chrom: {str(k): v for k, v in res.items()}
                                for chrom, res in a2_per_chrom.items()}

    summary = {
        "task": args.task,
        "n_total_dims": n_dims,
        "chroms": list(per_chrom.keys()),
        "per_chrom_n_pos_n_neg": {c: {"n_pos": p["n_pos"], "n_neg": p["n_neg"]}
                                    for c, p in per_chrom.items()},
        "analysis_1_dim_overlap": a1,
        "analysis_2_ablation": a2_output,
        "analysis_3_real_vs_shuffled_overlap": a3,
        "top_k_per_chrom": {c: per_chrom[c]["coef_ranking"][:100].tolist()
                              for c in per_chrom},
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[green]Wrote {out_path}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())