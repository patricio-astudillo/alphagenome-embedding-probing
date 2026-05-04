#!/usr/bin/env python
"""Phase E step 3 (multi-biosample, memory-aware): held-out biosample
transfer evaluations.

Generalized from cardiac-only to arbitrary held-out biosamples per
holdout_biosamples.yaml. Iterates over biosamples by default; pass
--biosample <name> to run one.

Per biosample, runs:
  E.1 — Apply chrom's cardiac-trained classifier to predict the held-out
        biosample's peak overlap, on all chrom bins (streamed in chunks).
        For cardiac biosamples (e.g. cardiac_myoblast) this is a
        positive-transfer test. For non-cardiac biosamples this acts as
        a negative control — we expect adult-cardiac to NOT predict
        non-cardiac peaks well.
  E.2 — Train a fresh L2 linear probe directly on the held-out biosample's
        peak labels using the chrom embedding. Compares to AG-track
        baselines (9-track combo, fair tissue-only).

Memory: subsamples negatives to N×n_pos in E.2 by default (N=5).

Usage:
  # All biosamples
  python phase_e_03_test_transfer_memsafe.py --config configs/config_chr1.yaml

  # Single biosample
  python phase_e_03_test_transfer_memsafe.py --config configs/config_chr1.yaml \\
      --biosample substantia_nigra

  # No subsampling
  python phase_e_03_test_transfer_memsafe.py --config configs/config_chr22.yaml \\
      --negative-sampling-multiple 0
"""
from __future__ import annotations

import argparse
import gc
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
from lib.data_io import load_chrom_data, results_path, stack_emb
from lib.tasks import build_task

sys.path.insert(0, str(Path(__file__).parent / "phase_e"))
from holdout_manifest import iter_biosamples


# Same as phase_d_02 v2 / phase_e_03 v1 — the 9 training biosample CURIEs
# we use for the AG 9-track combo baseline.
BIOSAMPLE_EXACT_CURIES: dict[str, str] = {
    "heart_left_ventricle":  "UBERON:0002084",
    "heart_right_ventricle": "UBERON:0002080",
    "heart_right_atrium":    "UBERON:0006631",
    "heart_left_atrium":     "UBERON:0002079",
    "liver":                 "UBERON:0002107",
    "brain":                 "UBERON:0000955",
    "kidney":                "UBERON:0002113",
    "skeletal_muscle":       "UBERON:0001774",
    "lung":                  "UBERON:0002048",
}


def find_index_field(entry: dict) -> int:
    for key in ("track_index", "index"):
        v = entry.get(key)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                continue
    return -1


def resolve_biosample_track_indices(track_metadata, biosample_curies):
    by_name = {n: [] for n in biosample_curies}
    for entry in track_metadata:
        curie = (entry.get("ontology_curie") or "").strip()
        idx = find_index_field(entry)
        if idx < 0:
            continue
        for biosample, target_curie in biosample_curies.items():
            if curie == target_curie:
                by_name[biosample].append(idx)
    return by_name


def evaluate_baseline_cv(X, y, df_class, cls_cfg) -> dict:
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
        "n_features": int(X.shape[1]) if X.ndim > 1 else 1,
    }


def subsample_for_e2(df_full, peak_col, neg_multiple, seed) -> pd.DataFrame:
    """Keep all positive bins, sample (neg_multiple × n_pos) negatives."""
    pos_mask = df_full[peak_col].values.astype(bool)
    n_pos = int(pos_mask.sum())
    n_neg_target = neg_multiple * n_pos

    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(~pos_mask)[0]

    if neg_multiple == 0 or n_neg_target >= len(neg_idx):
        return df_full

    rng = np.random.default_rng(seed)
    sampled_neg = rng.choice(neg_idx, size=n_neg_target, replace=False)
    keep = np.concatenate([pos_idx, sampled_neg])
    keep.sort()
    return df_full.iloc[keep].reset_index(drop=True)


def predict_in_chunks(scaler, clf, df, chunk_size: int) -> np.ndarray:
    scores = np.empty(len(df), dtype=np.float32)
    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))
        sub = df.iloc[start:end]
        X = stack_emb(sub)
        Xs = scaler.transform(X)
        scores[start:end] = clf.predict_proba(Xs)[:, 1].astype(np.float32)
        del X, Xs, sub
        if start % (chunk_size * 10) == 0:
            gc.collect()
    return scores


def run_one_biosample(biosample: dict, df: pd.DataFrame,
                       cfg: dict, out_dir: Path,
                       neg_mult: int, predict_chunk: int) -> dict | None:
    """Run E.1 + E.2 for a single biosample. Returns the summary dict or None."""
    name = biosample["name"]
    accession = biosample["accession"]
    curie = biosample["curie"]
    peak_col = f"{name}_peak"
    chrom = cfg["locus"]["chrom"]

    print(f"\n[bold]══════ {name} ({curie}, {accession}) ══════[/bold]")

    holdout_path = out_dir / "labels" / f"{chrom}_{name}_holdout_labels.parquet"
    if not holdout_path.exists():
        print(f"[red]{holdout_path} missing. Run phase_e_02 with "
              f"--biosample {name} first.[/red]")
        return None

    holdout_df = pd.read_parquet(holdout_path)[["bin_id", peak_col]]
    df_full = df.merge(holdout_df, on="bin_id", how="inner")
    n_pos = int(df_full[peak_col].sum())
    n_total = len(df_full)
    n_neg = n_total - n_pos
    print(f"[dim]  joined: {n_total} bins, {n_pos} positives "
          f"({100*n_pos/n_total:.2f}%)[/dim]")

    if n_pos < 50:
        print(f"[yellow]Only {n_pos} positives; results will be noisy.[/yellow]")

    cls_cfg = cfg["classifier"]
    rs = int(cls_cfg["random_state"])
    C = float(cls_cfg["C"])
    cw = cls_cfg["class_weight"]

    # ----- Phase E.1: classifier transfer (streaming predict) -----
    print(f"\n[bold]Phase E.1 — classifier transfer (chr-cardiac → {name})[/bold]")
    cardiac_task = build_task(df, cfg, "cardiac_vs_noncardiac")
    df_cardiac = df.iloc[np.where(cardiac_task.keep_mask)[0]].reset_index(drop=True)
    y_cardiac = cardiac_task.y[cardiac_task.keep_mask].astype(int)
    X_cardiac = stack_emb(df_cardiac)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    print(f"[dim]Training cardiac classifier on {len(X_cardiac)} bins "
          f"({int(y_cardiac.sum())} positive)...[/dim]")
    scaler = StandardScaler().fit(X_cardiac)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight=cw,
                              random_state=rs, solver="lbfgs")
    clf.fit(scaler.transform(X_cardiac), y_cardiac)
    del X_cardiac
    gc.collect()

    print(f"[dim]Streaming-predict on full {n_total} bins "
          f"(chunk={predict_chunk})...[/dim]")
    score_all = predict_in_chunks(scaler, clf, df_full, predict_chunk)
    y_holdout = df_full[peak_col].values.astype(int)

    if int(y_holdout.sum()) < 50 or int((y_holdout == 0).sum()) < 50:
        print(f"[red]Too few positives/negatives; skipping E.1[/red]")
        e1_real_auroc = float("nan")
        e1_shuf_auroc = float("nan")
    else:
        e1_real_auroc = float(roc_auc_score(y_holdout, score_all))
        rng = np.random.default_rng(rs)
        y_shuf = rng.permutation(y_holdout)
        e1_shuf_auroc = float(roc_auc_score(y_shuf, score_all))
        print(f"[green]E.1 transfer AUROC: {e1_real_auroc:.3f} "
              f"(shuffled {e1_shuf_auroc:.3f})[/green]")
        if abs(e1_real_auroc - 0.5) < 0.05:
            print(f"[yellow]E.1 near chance — adult-cardiac classifier "
                  f"doesn't carry information about {name} peaks.[/yellow]")

    del scaler, clf, score_all
    gc.collect()

    # ----- Phase E.2: representation transfer (with subsampling) -----
    print(f"\n[bold]Phase E.2 — representation transfer "
          f"(fresh probe on {name})[/bold]")
    if neg_mult > 0:
        df_class = subsample_for_e2(df_full, peak_col, neg_mult, rs)
        print(f"[dim]Subsampled negatives to {neg_mult}× positives. "
              f"Classifier set: {len(df_class)} bins "
              f"({int(df_class[peak_col].sum())} positives, "
              f"{100*df_class[peak_col].mean():.2f}%)[/dim]")
    else:
        df_class = df_full
        print(f"[dim]No subsampling. Using all {len(df_class)} bins[/dim]")

    y = df_class[peak_col].values.astype(int)
    X_emb = stack_emb(df_class)
    print(f"[dim]Embedding matrix: {X_emb.shape}, {X_emb.nbytes / 1e9:.1f} GB[/dim]")

    print(f"[dim]Running embedding probe (3072-dim)...[/dim]")
    e2_emb_results = evaluate_baseline_cv(X_emb, y, df_class, cls_cfg)
    e2_emb_real = (float(np.mean(e2_emb_results["real_aurocs"]))
                    if e2_emb_results["real_aurocs"] else float("nan"))
    e2_emb_shuf = (float(np.mean(e2_emb_results["shuffled_aurocs"]))
                    if e2_emb_results["shuffled_aurocs"] else float("nan"))
    print(f"[dim]  embedding: real={e2_emb_real:.3f}, "
          f"shuffled={e2_emb_shuf:.3f}[/dim]")
    del X_emb
    gc.collect()

    # AG-track baselines
    predict_path = out_dir / "predict" / f"{chrom}_dnase_128bp.parquet"
    track_metadata_path = out_dir / "predict" / "track_metadata_dnase.json"
    e2_combo_real = e2_combo_shuf = float("nan")
    e2_tissue_real = e2_tissue_shuf = float("nan")
    used_names = []
    n_tissue_tracks = 0
    e2_combo_results = None
    e2_tissue_results = None

    if predict_path.exists() and track_metadata_path.exists():
        print(f"[dim]Loading AG predict() DNase tracks...[/dim]")
        pred_df = pd.read_parquet(predict_path)[["bin_id", "dnase_tracks"]]
        df_class_t = df_class.merge(pred_df, on="bin_id", how="inner")
        del pred_df
        gc.collect()
        if len(df_class_t) < len(df_class):
            print(f"[yellow]Lost {len(df_class) - len(df_class_t)} bins[/yellow]")
            y_aligned = df_class_t[peak_col].values.astype(int)
        else:
            y_aligned = y
        X_track = np.stack([np.asarray(v, dtype=np.float32)
                              for v in df_class_t["dnase_tracks"]])
        print(f"[dim]  track matrix: {X_track.shape}, "
              f"{X_track.nbytes / 1e9:.1f} GB[/dim]")

        track_metadata = json.loads(track_metadata_path.read_text())
        track_indices = resolve_biosample_track_indices(track_metadata,
                                                          BIOSAMPLE_EXACT_CURIES)
        cols = []
        for tname in BIOSAMPLE_EXACT_CURIES:
            valid = [i for i in track_indices.get(tname, [])
                       if i < X_track.shape[1]]
            if valid:
                cols.append(X_track[:, valid].mean(axis=1))
                used_names.append(tname)
        X_n = np.stack(cols, axis=1)
        print(f"[dim]Running 9-track combo ({len(used_names)} biosamples)...[/dim]")
        e2_combo_results = evaluate_baseline_cv(X_n, y_aligned, df_class_t, cls_cfg)
        e2_combo_real = (float(np.mean(e2_combo_results["real_aurocs"]))
                          if e2_combo_results["real_aurocs"] else float("nan"))
        e2_combo_shuf = (float(np.mean(e2_combo_results["shuffled_aurocs"]))
                          if e2_combo_results["shuffled_aurocs"] else float("nan"))
        print(f"[dim]  9-track: real={e2_combo_real:.3f}, "
              f"shuffled={e2_combo_shuf:.3f}[/dim]")

        tissue_track_indices = sorted({
            find_index_field(e) for e in track_metadata
            if e.get("biosample_type") == "tissue" and find_index_field(e) >= 0
        })
        tissue_track_indices = [i for i in tissue_track_indices
                                  if i < X_track.shape[1]]
        n_tissue_tracks = len(tissue_track_indices)
        if tissue_track_indices:
            X_tissue = X_track[:, tissue_track_indices]
            print(f"[dim]Running fair tissue-only ({n_tissue_tracks} tracks)...[/dim]")
            e2_tissue_results = evaluate_baseline_cv(X_tissue, y_aligned,
                                                       df_class_t, cls_cfg)
            e2_tissue_real = (float(np.mean(e2_tissue_results["real_aurocs"]))
                                if e2_tissue_results["real_aurocs"] else float("nan"))
            e2_tissue_shuf = (float(np.mean(e2_tissue_results["shuffled_aurocs"]))
                                if e2_tissue_results["shuffled_aurocs"] else float("nan"))
            print(f"[dim]  tissue-only: real={e2_tissue_real:.3f}, "
                  f"shuffled={e2_tissue_shuf:.3f}[/dim]")
        del X_track, df_class_t
        gc.collect()
    else:
        print(f"[yellow]No predict() output found at {predict_path}; "
              f"skipping AG-track baselines.[/yellow]")

    # ----- Summary table -----
    print(f"\n[bold]Phase E results on {chrom} (held-out: {name})[/bold]\n")
    tbl = Table(title=f"{name} peak prediction (held out from AG)")
    for c in ["test", "approach", "AUROC", "shuffled", "Δ"]:
        tbl.add_column(c)
    tbl.add_row("E.1", f"chr-cardiac → {name}",
                f"{e1_real_auroc:.3f}", f"{e1_shuf_auroc:.3f}",
                f"{e1_real_auroc - e1_shuf_auroc:+.3f}")
    tbl.add_row("E.2", "fresh embedding probe (3072d)",
                f"{e2_emb_real:.3f}", f"{e2_emb_shuf:.3f}",
                f"{e2_emb_real - e2_emb_shuf:+.3f}")
    if not np.isnan(e2_combo_real):
        tbl.add_row("E.2", f"learned {len(used_names)}-track AG combo",
                    f"{e2_combo_real:.3f}", f"{e2_combo_shuf:.3f}",
                    f"{e2_combo_real - e2_combo_shuf:+.3f}")
    if not np.isnan(e2_tissue_real):
        tbl.add_row("E.2", f"fair tissue-only AG ({n_tissue_tracks} tracks)",
                    f"{e2_tissue_real:.3f}", f"{e2_tissue_shuf:.3f}",
                    f"{e2_tissue_real - e2_tissue_shuf:+.3f}")
    print(tbl)

    summary = {
        "chromosome": chrom,
        "holdout_biosample": name,
        "holdout_accession": accession,
        "holdout_curie": curie,
        "holdout_biosample_type": biosample.get("biosample_type", ""),
        "n_total_bins": int(n_total),
        "n_pos": int(n_pos),
        "negative_sampling_multiple": neg_mult,
        "n_e2_classifier_bins": int(len(df_class)),
        "e1_classifier_transfer": {
            "real_auroc": e1_real_auroc,
            "shuffled_auroc": e1_shuf_auroc,
        },
        "e2_representation_transfer": {
            "embedding": {
                "real_aurocs": e2_emb_results["real_aurocs"],
                "shuffled_aurocs": e2_emb_results["shuffled_aurocs"],
                "real_mean": e2_emb_real,
                "shuf_mean": e2_emb_shuf,
            },
            "ag_9track_combo": {
                "real_mean": e2_combo_real,
                "shuf_mean": e2_combo_shuf,
                "n_features": len(used_names),
            } if e2_combo_results else None,
            "ag_tissue_only": {
                "real_mean": e2_tissue_real,
                "shuf_mean": e2_tissue_shuf,
                "n_features": n_tissue_tracks,
            } if e2_tissue_results else None,
        },
    }
    out_path = out_dir / "results" / f"{chrom}_{name}_phase_e_holdout.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[green]Wrote {out_path}[/green]")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--biosample", default=None,
                    help="Specific biosample name. Default: all in manifest.")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--negative-sampling-multiple", type=int, default=5,
                    help="Keep N×n_pos negatives in E.2 (0 = no subsampling)")
    ap.add_argument("--predict-chunk-size", type=int, default=50_000,
                    help="Chunk size for E.1 streaming prediction")
    args = ap.parse_args()

    cfg = load_config(args.config)
    chrom = cfg["locus"]["chrom"]
    out_dir = Path(cfg["output_dir"]).resolve()

    print(f"[dim]Loading {chrom} embeddings and labels...[/dim]")
    df, _ = load_chrom_data(out_dir, chrom)
    print(f"[dim]  {len(df)} total bins[/dim]")

    biosamples = iter_biosamples(args.biosample,
                                    Path(args.manifest) if args.manifest
                                    else None)
    print(f"[bold]Phase E step 3 (multi-biosample)[/bold]")
    print(f"[dim]chromosome: {chrom}, biosamples: {len(biosamples)}[/dim]")

    summaries = []
    for biosample in biosamples:
        s = run_one_biosample(biosample, df, cfg, out_dir,
                                args.negative_sampling_multiple,
                                args.predict_chunk_size)
        if s:
            summaries.append(s)

    # Aggregate cross-biosample summary table
    if len(summaries) > 1:
        print(f"\n[bold]══════ Aggregate summary across "
              f"{len(summaries)} biosamples ══════[/bold]\n")
        tbl = Table(title=f"Multi-biosample Phase E results on {chrom}")
        for c in ["biosample", "type", "n_pos", "E.1 AUROC", "E.2 emb",
                   "E.2 9-track", "E.2 tissue"]:
            tbl.add_column(c)
        for s in summaries:
            e1 = s["e1_classifier_transfer"]["real_auroc"]
            e2_emb = s["e2_representation_transfer"]["embedding"]["real_mean"]
            e2_combo = s["e2_representation_transfer"]["ag_9track_combo"]
            e2_combo_v = e2_combo["real_mean"] if e2_combo else float("nan")
            e2_tiss = s["e2_representation_transfer"]["ag_tissue_only"]
            e2_tiss_v = e2_tiss["real_mean"] if e2_tiss else float("nan")
            tbl.add_row(
                s["holdout_biosample"],
                s.get("holdout_biosample_type", ""),
                str(s["n_pos"]),
                f"{e1:.3f}",
                f"{e2_emb:.3f}",
                f"{e2_combo_v:.3f}" if not np.isnan(e2_combo_v) else "—",
                f"{e2_tiss_v:.3f}" if not np.isnan(e2_tiss_v) else "—",
            )
        print(tbl)

    return 0 if summaries else 1


if __name__ == "__main__":
    raise SystemExit(main())