#!/usr/bin/env python
"""Phase D step 2: Heads-vs-embeddings comparison.

Three baselines, all evaluated with the same coord-blocked CV harness as
the embedding classifier:

  Baseline A — single-best-head (descriptive)
    For each cardiac biosample's AG DNase track, compute AUROC vs the
    cardiac_consistent label directly. Report each track's AUROC; the
    "single best head" is the one with the highest. Not a learned model.

  Baseline B — learned 9-track combo (matched-input fair comparison)
    For each bin, build a 9-dim feature vector of AG's predicted DNase
    signal at the 9 ENCODE biosamples we use. Train a logistic regression
    classifier with the same CV as the embedding probe.

  Baseline C — full N-track DNase classifier (upper bound)
    Use AG's full DNase tracks as features. Train a logistic regression
    classifier with the same CV as the embedding probe.

The biosample-to-track-index mapping is built from
<output_dir>/predict/track_metadata_dnase.json, which is a JSON dump of
AG's official metadata (extracted via phase_d_00). Matching is done by
biosample_name (case-insensitive substring match) since UBERON CURIEs
sometimes disagree between sources.

Usage:
  python phase_d_02_compare_heads.py --config configs/config_chr22.yaml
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
from lib.classify import (assign_blocks, evaluate_one_fold, fold_specs)
from lib.config import load_config
from lib.data_io import (load_chrom_data, load_within_results, results_path,
                          stack_emb)
from lib.tasks import build_task


# Map our biosample names → biosample_name patterns to match in AG's
# metadata. Each value is a list of acceptable substrings (case-insensitive,
# any-of). Built by inspecting AG's actual metadata to ensure tracks are
# discoverable. UBERON CURIEs are also listed for reference but matching
# uses the names since CURIE assignment isn't always 1:1.
# Exact UBERON CURIEs matching our ENCODE biosample setup. We use exact
# match (not name pattern) to ensure the AG head we compare against is
# the same biosample we trained the embedding probe against. Loose name
# patterns would pull in lobes/segments (e.g. left lobe of liver) that
# weren't in our ENCODE training set, diluting the comparison.
BIOSAMPLE_EXACT_CURIES: dict[str, str] = {
    "heart_left_ventricle":  "UBERON:0002084",  # AG track 257
    "heart_right_ventricle": "UBERON:0002080",  # AG track 256
    "heart_right_atrium":    "UBERON:0006631",  # AG track 285 (matches our
                                                  # ENCODE biosample exactly)
    "heart_left_atrium":     "UBERON:0002079",  # AG track 255
    "liver":                 "UBERON:0002107",  # AG track 260
    "brain":                 "UBERON:0000955",  # AG track 221
    "kidney":                "UBERON:0002113",  # AG track 262
    "skeletal_muscle":       "UBERON:0001774",  # AG track 245 (muscle of trunk)
    "lung":                  "UBERON:0002048",  # AG track 253
}


def find_index_field(entry: dict) -> int:
    """The metadata JSON may use 'index' or 'track_index' for the int
    column index. Handle both."""
    for key in ("track_index", "index"):
        v = entry.get(key)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                continue
    return -1


def resolve_biosample_track_indices(
    track_metadata: list[dict], biosample_curies: dict[str, str]
) -> dict[str, list[int]]:
    """For each biosample, find AG DNase track indices whose ontology_curie
    matches exactly. Returns {biosample_name: [track_indices]}."""
    by_name: dict[str, list[int]] = {n: [] for n in biosample_curies}
    for entry in track_metadata:
        curie = (entry.get("ontology_curie") or "").strip()
        idx = find_index_field(entry)
        if idx < 0:
            continue
        for biosample, target_curie in biosample_curies.items():
            if curie == target_curie:
                by_name[biosample].append(idx)
    return by_name


def load_dnase_tracks(predict_path: Path, label_df: pd.DataFrame
                       ) -> tuple[np.ndarray, pd.DataFrame]:
    """Load the saved DNase-128bp track parquet, join with labels, return
    (X_full, df_class) where X_full is the (n_bins, n_tracks) DNase track
    matrix on the discriminative bins only."""
    if not predict_path.exists():
        raise FileNotFoundError(f"{predict_path} missing — run "
                                f"phase_d_01_extract_predict.py first")
    pred_df = pd.read_parquet(predict_path)
    pred_df = pred_df[["bin_id", "dnase_tracks"]]
    joined = label_df.merge(pred_df, on="bin_id", how="inner")
    X = np.stack([np.asarray(v, dtype=np.float32)
                   for v in joined["dnase_tracks"]])
    return X, joined


def evaluate_baseline_descriptive(
    X_track: np.ndarray, y: np.ndarray, track_indices: dict[str, list[int]]
) -> dict:
    """Baseline A: per-biosample-track raw-AUROC (no learned classifier)."""
    from sklearn.metrics import roc_auc_score
    out = {}
    for name, indices in track_indices.items():
        if not indices:
            out[name] = {"auroc": float("nan"), "n_tracks": 0,
                         "track_indices": [], "note": "no AG track matches"}
            continue
        valid = [i for i in indices if i < X_track.shape[1]]
        if not valid:
            out[name] = {"auroc": float("nan"), "n_tracks": len(indices),
                         "track_indices": indices,
                         "note": f"all indices >= {X_track.shape[1]}"}
            continue
        score = X_track[:, valid].mean(axis=1)
        try:
            a = float(roc_auc_score(y, score))
        except ValueError:
            a = float("nan")
        out[name] = {"auroc": a, "n_tracks": len(valid),
                      "track_indices": valid}
    return out


def evaluate_baseline_cv(
    X: np.ndarray, y: np.ndarray, df_class: pd.DataFrame, cls_cfg: dict,
) -> dict:
    """Run the same coord-blocked CV harness on a feature matrix X."""
    n_blocks = int(cls_cfg["n_blocks"])
    cv_test_blocks = int(cls_cfg["cv_test_blocks"])
    cv_n_folds = int(cls_cfg["cv_n_folds"])
    rs = int(cls_cfg["random_state"])
    C = float(cls_cfg["C"])
    cw = cls_cfg["class_weight"]

    blocks = assign_blocks(df_class["start"].values, n_blocks)
    folds = fold_specs(n_blocks, cv_test_blocks, cv_n_folds, rs)

    real_aurocs, shuf_aurocs = [], []
    for tr_b, te_b in folds:
        r = evaluate_one_fold(X, y, blocks, tr_b, te_b, C, cw, rs)
        s = evaluate_one_fold(X, y, blocks, tr_b, te_b, C, cw, rs,
                                shuffle_labels=True)
        if not np.isnan(r["auroc"]):
            real_aurocs.append(r["auroc"])
        if not np.isnan(s["auroc"]):
            shuf_aurocs.append(s["auroc"])

    return {
        "real_aurocs": real_aurocs,
        "shuffled_aurocs": shuf_aurocs,
        "n_features": int(X.shape[1]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", default="cardiac_vs_noncardiac")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"]).resolve()
    chrom = cfg["locus"]["chrom"]

    track_metadata_path = out_dir / "predict" / "track_metadata_dnase.json"
    if not track_metadata_path.exists():
        print(f"[red]Missing {track_metadata_path}. Run phase_d_01 first.[/red]")
        return 2
    track_metadata = json.loads(track_metadata_path.read_text())
    print(f"[dim]Loaded {len(track_metadata)} DNase tracks from catalog[/dim]")

    track_indices = resolve_biosample_track_indices(track_metadata,
                                                       BIOSAMPLE_EXACT_CURIES)

    tbl = Table(title="Biosample → AG DNase track resolution")
    tbl.add_column("biosample")
    tbl.add_column("# tracks matched")
    tbl.add_column("indices")
    tbl.add_column("matched biosample_names (sample)")
    n_matched = 0
    for name, idxs in track_indices.items():
        if idxs:
            n_matched += 1
        # Sample biosample names for the matched indices
        matched_names = []
        for entry in track_metadata:
            if find_index_field(entry) in idxs:
                bn = entry.get("biosample_name", "?")
                if bn not in matched_names:
                    matched_names.append(bn)
        names_str = ", ".join(matched_names[:3])
        tbl.add_row(name, str(len(idxs)),
                    str(idxs[:5]) + ("..." if len(idxs) > 5 else ""),
                    names_str[:60])
    print(tbl)
    if n_matched < 4:
        print(f"[red]Only {n_matched}/9 biosamples matched AG tracks. "
              f"Heads comparison won't be informative. Inspect "
              f"{track_metadata_path} to debug name patterns.[/red]")
        return 1

    print("\n[dim]Loading embedding and labels...[/dim]")
    df, _ = load_chrom_data(out_dir, chrom)
    spec = build_task(df, cfg, args.task)
    df_class = df.iloc[np.where(spec.keep_mask)[0]].reset_index(drop=True)
    y = spec.y[spec.keep_mask].astype(int)
    X_emb = stack_emb(df_class)
    print(f"[dim]Discriminative bins: {len(df_class)}[/dim]")

    print("\n[dim]Loading AG predict() DNase tracks...[/dim]")
    predict_path = out_dir / "predict" / f"{chrom}_dnase_128bp.parquet"
    X_track_full, joined_class_df = load_dnase_tracks(
        predict_path,
        df_class[["bin_id", "start", "end"]],
    )
    if len(joined_class_df) != len(df_class):
        print(f"[yellow]Track parquet covers {len(joined_class_df)} of "
              f"{len(df_class)} discriminative bins.[/yellow]")
        df_class = df_class[df_class["bin_id"].isin(joined_class_df["bin_id"])
                              ].reset_index(drop=True)
        keep_idx = [i for i, b in enumerate(df["bin_id"].values)
                     if b in set(df_class["bin_id"])]
        y = spec.y[np.array(keep_idx)].astype(int)
        X_emb = stack_emb(df_class)
    X_track = X_track_full
    print(f"[dim]Track matrix: {X_track.shape}[/dim]")

    cls_cfg = cfg["classifier"]

    print(f"\n[bold]Baseline A — descriptive single-track AUROCs[/bold]")
    a_results = evaluate_baseline_descriptive(X_track, y, track_indices)
    tbl_a = Table(title="Per-biosample raw AUROC (no learned classifier)")
    tbl_a.add_column("biosample")
    tbl_a.add_column("n_tracks")
    tbl_a.add_column("AUROC vs cardiac_consistent")
    for name, r in a_results.items():
        if r["n_tracks"] == 0:
            tbl_a.add_row(name, "0", "—")
        else:
            tbl_a.add_row(name, str(r["n_tracks"]), f"{r['auroc']:.3f}")
    print(tbl_a)
    valid_a = [(n, r) for n, r in a_results.items() if r["n_tracks"] > 0]
    if valid_a:
        best = max(valid_a, key=lambda kv: kv[1]["auroc"])
        print(f"[dim]Single best head: {best[0]} (AUROC {best[1]['auroc']:.3f})[/dim]")
    else:
        best = ("none", {"auroc": float("nan"), "n_tracks": 0})

    print(f"\n[bold]Baseline B — learned biosample-track combo[/bold]")
    cols = []
    used_names = []
    for name in BIOSAMPLE_EXACT_CURIES:
        idx_list = track_indices.get(name, [])
        valid_idx = [i for i in idx_list if i < X_track.shape[1]]
        if valid_idx:
            cols.append(X_track[:, valid_idx].mean(axis=1))
            used_names.append(name)
    X_n = np.stack(cols, axis=1)
    print(f"[dim]Feature matrix: {X_n.shape} (using {used_names})[/dim]")
    b_results = evaluate_baseline_cv(X_n, y, df_class, cls_cfg)
    print(f"[dim]Real AUROC mean: {np.mean(b_results['real_aurocs']):.3f}, "
          f"Shuffled: {np.mean(b_results['shuffled_aurocs']):.3f}[/dim]")

    print(f"\n[bold]Baseline C — full {X_track.shape[1]}-track DNase classifier[/bold]")
    c_results = evaluate_baseline_cv(X_track, y, df_class, cls_cfg)
    print(f"[dim]Real AUROC mean: {np.mean(c_results['real_aurocs']):.3f}, "
          f"Shuffled: {np.mean(c_results['shuffled_aurocs']):.3f}[/dim]")

    # Baseline D — fair: restrict to whole-tissue tracks only.
    # Our embedding probe was trained against ENCODE peak labels from 9
    # tissue-level biosamples (biosample_type='tissue'). The full 384-track
    # baseline includes 200+ cell lines, primary cells, and in vitro
    # differentiated cells — feature classes our embedding probe was never
    # trained against. Restricting to tissue-only makes the comparison
    # apples-to-apples.
    print(f"\n[bold]Baseline D — fair tissue-only DNase classifier[/bold]")
    tissue_track_indices = sorted({
        find_index_field(e) for e in track_metadata
        if e.get("biosample_type") == "tissue"
        and find_index_field(e) >= 0
    })
    tissue_track_indices = [i for i in tissue_track_indices
                              if i < X_track.shape[1]]
    if not tissue_track_indices:
        print("[yellow]No tissue tracks found; skipping baseline D[/yellow]")
        d_results = None
        d_real = float("nan")
        d_shuf = float("nan")
    else:
        X_tissue = X_track[:, tissue_track_indices]
        print(f"[dim]Feature matrix: {X_tissue.shape} "
              f"({len(tissue_track_indices)} tissue-type tracks)[/dim]")
        d_results = evaluate_baseline_cv(X_tissue, y, df_class, cls_cfg)
        d_real = float(np.mean(d_results["real_aurocs"])) if d_results["real_aurocs"] else float("nan")
        d_shuf = float(np.mean(d_results["shuffled_aurocs"])) if d_results["shuffled_aurocs"] else float("nan")
        print(f"[dim]Real AUROC mean: {d_real:.3f}, Shuffled: {d_shuf:.3f}[/dim]")

    emb_results = load_within_results(out_dir, chrom)
    if emb_results and emb_results.get("real_aurocs"):
        emb_real_mean = float(np.mean(emb_results["real_aurocs"]))
        emb_shuf_mean = float(np.mean(emb_results["shuffled_aurocs"]))
    else:
        print("[yellow]Recomputing embedding baseline (no JSON found)[/yellow]")
        e_results = evaluate_baseline_cv(X_emb, y, df_class, cls_cfg)
        emb_real_mean = float(np.mean(e_results["real_aurocs"]))
        emb_shuf_mean = float(np.mean(e_results["shuffled_aurocs"]))

    print(f"\n[bold]Comparison summary on {chrom}[/bold]\n")
    cmp = Table(title=f"Embeddings vs AG heads on {chrom}, "
                       f"task={args.task}")
    cmp.add_column("approach")
    cmp.add_column("# features")
    cmp.add_column("real AUROC")
    cmp.add_column("shuffled AUROC")
    cmp.add_column("Δ vs shuffled")
    cmp.add_column("Δ vs embeddings")

    cmp.add_row("Embedding linear probe (REFERENCE)",
                "3072",
                f"{emb_real_mean:.3f}", f"{emb_shuf_mean:.3f}",
                f"{emb_real_mean - emb_shuf_mean:+.3f}", "—")

    if best[1]["n_tracks"] > 0:
        cmp.add_row(f"Single best head ({best[0]})",
                    f"1 of {best[1]['n_tracks']}",
                    f"{best[1]['auroc']:.3f}", "—",
                    "—",
                    f"{best[1]['auroc'] - emb_real_mean:+.3f}")

    b_real = float(np.mean(b_results["real_aurocs"])) if b_results["real_aurocs"] else float("nan")
    b_shuf = float(np.mean(b_results["shuffled_aurocs"])) if b_results["shuffled_aurocs"] else float("nan")
    cmp.add_row(f"Learned {len(used_names)}-biosample-track combo",
                str(len(used_names)),
                f"{b_real:.3f}", f"{b_shuf:.3f}",
                f"{b_real - b_shuf:+.3f}",
                f"{b_real - emb_real_mean:+.3f}")

    c_real = float(np.mean(c_results["real_aurocs"])) if c_results["real_aurocs"] else float("nan")
    c_shuf = float(np.mean(c_results["shuffled_aurocs"])) if c_results["shuffled_aurocs"] else float("nan")
    cmp.add_row(f"Full {X_track.shape[1]}-track DNase classifier",
                str(X_track.shape[1]),
                f"{c_real:.3f}", f"{c_shuf:.3f}",
                f"{c_real - c_shuf:+.3f}",
                f"{c_real - emb_real_mean:+.3f}")

    if d_results is not None:
        cmp.add_row(f"Fair tissue-only DNase classifier",
                    str(len(tissue_track_indices)),
                    f"{d_real:.3f}", f"{d_shuf:.3f}",
                    f"{d_real - d_shuf:+.3f}",
                    f"{d_real - emb_real_mean:+.3f}")

    print(cmp)

    print("\n[bold]Verdict:[/bold]")
    gap_to_full = c_real - emb_real_mean
    gap_to_fair = (d_real - emb_real_mean) if d_results is not None else float("nan")
    gap_to_b = b_real - emb_real_mean

    print(f"[dim]Gap embeddings → 9-track combo:        {gap_to_b:+.3f}[/dim]")
    if d_results is not None:
        print(f"[dim]Gap embeddings → fair tissue-only:      {gap_to_fair:+.3f}[/dim]")
    print(f"[dim]Gap embeddings → full {X_track.shape[1]}-track:  {gap_to_full:+.3f}[/dim]")

    # Use the fair baseline (D) for the primary verdict, fall back to C
    primary_gap = gap_to_fair if d_results is not None and not np.isnan(gap_to_fair) else gap_to_full
    primary_label = "fair tissue-only" if d_results is not None else f"full {X_track.shape[1]}-track"
    if abs(primary_gap) < 0.03:
        print(f"[green]COMPETITIVE: Embeddings match the {primary_label} AG "
              f"classifier (gap {primary_gap:+.3f}). Embeddings recover "
              f"essentially all of AG's tissue-specific information.[/green]")
    elif primary_gap < 0:
        print(f"[green]EMBEDDINGS WIN: Embeddings beat the {primary_label} "
              f"classifier by {-primary_gap:.3f}.[/green]")
    elif primary_gap < 0.10:
        print(f"[yellow]CLOSE: {primary_label} classifier beats embeddings by "
              f"{primary_gap:.3f}.[/yellow]")
    else:
        print(f"[red]LARGE GAP: {primary_label} classifier beats embeddings by "
              f"{primary_gap:.3f}.[/red]")

    summary = {
        "task": args.task,
        "chromosome": chrom,
        "n_discriminative_bins": int(len(df_class)),
        "biosample_track_indices": {n: track_indices[n]
                                       for n in track_indices},
        "n_total_tracks_in_predict": int(X_track.shape[1]),
        "baseline_a_descriptive": a_results,
        "baseline_b_combo": b_results,
        "baseline_c_full_tracks": c_results,
        "baseline_d_fair_tissue_only": (d_results if d_results is not None
                                          else {"skipped": True}),
        "n_tissue_only_tracks": (len(tissue_track_indices)
                                  if d_results is not None else 0),
        "embedding_reference": {
            "real_mean": emb_real_mean,
            "shuf_mean": emb_shuf_mean,
        },
        "comparison": {
            "embedding_real_mean": emb_real_mean,
            "single_best_head_auroc": best[1].get("auroc", float("nan")),
            "single_best_head_name": best[0],
            "combo_real_mean": b_real,
            "full_track_real_mean": c_real,
            "fair_tissue_real_mean": d_real if d_results is not None else float("nan"),
            "gap_full_minus_emb": gap_to_full,
            "gap_combo_minus_emb": gap_to_b,
            "gap_fair_minus_emb": gap_to_fair,
        },
    }
    out_path = results_path(out_dir, chrom, suffix="phase_d_heads_comparison")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[green]Wrote {out_path}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())