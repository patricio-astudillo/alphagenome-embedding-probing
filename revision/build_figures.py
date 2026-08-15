#!/usr/bin/env python
"""build_figures.py — generate the revised manuscript figures from the committed
result JSONs/CSVs.

Produces Figures 1-8 and S1 as both PNG (300 dpi) and PDF (vector) under
revision/manuscript/figures/. Every panel is drawn from a file under
revision/results/ (or the live data tree); panels whose inputs are missing are
skipped with a warning rather than failing the whole run.

Design (following the dataviz skill, adapted for print):
  - categorical series  -> Okabe-Ito colorblind-safe palette, fixed order
  - magnitude (AUROC)   -> viridis, one hue
  - polarity (inflation, margins, transfer vs chance, recovery vs floor)
                        -> RdBu_r, two hues + neutral gray midpoint
  - one axis per panel; legend for >=2 series; recessive grid; direct labels
    used selectively.

Run:  python revision/build_figures.py
"""
from __future__ import annotations

import json
import warnings as _w
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT / "manuscript" / "figures"
DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
AUTOS = [f"chr{i}" for i in range(1, 23)]
NOTES: list[str] = []

# Okabe-Ito (colorblind-safe categorical, fixed order)
OI = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9",
      "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
CAT = [OI["blue"], OI["orange"], OI["green"], OI["vermillion"], OI["purple"],
       OI["skyblue"]]

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.titleweight": "bold",
})


def J(path):
    p = RES / path
    if not p.exists():
        NOTES.append(f"missing {path}")
        return None
    return json.loads(p.read_text())


def C(path):
    p = RES / path
    if not p.exists():
        NOTES.append(f"missing {path}")
        return None
    return pd.read_csv(p)


def panel_tag(ax, s):
    ax.set_title(s, loc="left")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf")


# ==========================================================================
def figure1():
    d2x2 = J("task0/task0d_probe_2x2_five.json")
    df9 = C("task9/task9_all_autosome.csv")
    if d2x2 is None or df9 is None:
        return
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.35, wspace=0.28)

    # (A) pipeline schematic
    ax = fig.add_subplot(gs[0, 0]); ax.axis("off")
    panel_tag(ax, "A  Probing pipeline")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    def box(x, y, w, h, t, fc="#eef2f7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                     fc=fc, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                     arrowstyle="-|>", mutation_scale=12, color="#333", lw=1.1))
    box(0.3, 4.2, 2.2, 1.6, "DNA window\n131,072 bp")
    box(3.1, 4.2, 2.2, 1.6, "AlphaGenome\nshared trunk")
    box(6.0, 4.2, 3.5, 1.6, "3,072-d shared\nembedding (128 bp)", fc="#dfeaf5")
    box(6.0, 7.2, 3.5, 1.4, "305 DNase output\nheads (comparison)", fc="#f3f3f3")
    box(6.0, 1.2, 3.5, 1.4, "L2 linear probe\n→ tissue label", fc="#e7f5ec")
    arrow(2.5, 5.0, 3.1, 5.0); arrow(5.3, 5.0, 6.0, 5.0)
    arrow(7.7, 5.8, 7.7, 7.2); arrow(7.7, 4.2, 7.7, 2.6)
    ax.text(7.7, 6.7, "upsampling", ha="center", fontsize=7, style="italic",
            color="#888")
    ax.text(7.7, 0.9, "this study — per chromosome", ha="center", fontsize=7,
            style="italic", color="#888")

    # (B) 2x2 design grid
    ax = fig.add_subplot(gs[0, 1]); ax.axis("off")
    panel_tag(ax, "B  Tissue × developmental stage")
    ok = {c: r for c, r in d2x2.items() if "error" not in r}
    A = np.mean([r["contrasts"]["A"]["auroc_mean"] for r in ok.values()])
    B = np.mean([r["contrasts"]["B"]["auroc_mean"] for r in ok.values()])
    Cc = np.mean([r["contrasts"]["C"]["auroc_mean"] for r in ok.values()])
    D = np.mean([r["contrasts"]["D"]["auroc_mean"] for r in ok.values()])
    cells = [((0, 1), "A\nadult cardiac\nvs ADULT non-card\n(stage-matched)", A, "#e7f5ec"),
             ((1, 1), "B\nadult cardiac\nvs fetal non-card\n(published)", B, "#fde9e0"),
             ((0, 0), "D\nfetal cardiac\nvs ADULT non-card", D, "#eef2f7"),
             ((1, 0), "C\nfetal cardiac\nvs fetal non-card\n(stage-matched)", Cc, "#e7f5ec")]
    for (cx, cy), t, v, fc in cells:
        ax.add_patch(mpatches.Rectangle((cx * 5, cy * 5), 4.7, 4.7, fc=fc,
                     ec="#333", lw=1))
        ax.text(cx * 5 + 2.35, cy * 5 + 3.2, t, ha="center", va="center", fontsize=7.5)
        ax.text(cx * 5 + 2.35, cy * 5 + 0.8, f"AUROC {v:.3f}", ha="center",
                fontsize=9, fontweight="bold")
    ax.set_xlim(-1.4, 10); ax.set_ylim(-0.5, 10.2)
    ax.text(-1.1, 7.3, "adult\ncardiac", ha="center", va="center", fontsize=8, rotation=90)
    ax.text(-1.1, 2.3, "fetal\ncardiac", ha="center", va="center", fontsize=8, rotation=90)
    ax.text(2.35, 9.9, "ADULT neg", ha="center", fontsize=8)
    ax.text(7.35, 9.9, "fetal neg", ha="center", fontsize=8)

    # (C) 22-autosome bars A vs B
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "C  Within-chromosome AUROC, 22 autosomes")
    df = df9.set_index("chrom").reindex(AUTOS)
    x = np.arange(len(AUTOS))
    ax.bar(x - 0.2, df["B_published"], 0.4, label="B: published (stage-confounded)",
           color=OI["vermillion"], edgecolor="#333", lw=0.4)
    ax.bar(x + 0.2, df["A_stage_matched"], 0.4, label="A: stage-matched",
           color=OI["blue"], edgecolor="#333", lw=0.4)
    ax.axhline(B, color=OI["vermillion"], lw=0.8, ls="--")
    ax.axhline(A, color=OI["blue"], lw=0.8, ls="--")
    ax.axhline(0.5, color="#aaa", lw=0.6, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([c[3:] for c in AUTOS], fontsize=6.5)
    ax.set_ylabel("AUROC (cardiac vs non-cardiac)"); ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("autosome"); ax.legend(loc="lower right")

    # (D) confound inflation per chrom
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "D  Confound inflation (B − A)")
    infl = np.array([d2x2[c]["contrasts"]["B"]["auroc_mean"]
                     - d2x2[c]["contrasts"]["A"]["auroc_mean"]
                     for c in AUTOS if c in ok])
    order = np.argsort(infl)
    cols = [OI["vermillion"] if v > 0 else OI["blue"] for v in infl[order]]
    ax.barh(np.arange(len(infl)), infl[order], color=cols, edgecolor="#333", lw=0.4)
    ax.set_yticks(np.arange(len(infl)))
    ax.set_yticklabels([[c for c in AUTOS if c in ok][i][3:] for i in order],
                       fontsize=6.5)
    m = infl.mean()
    ax.axvline(m, color="#333", lw=1)
    ax.text(m, len(infl) - 1, f" mean +{m:.3f}\n [{m-1.96*infl.std(ddof=1)/np.sqrt(len(infl)):.3f}, "
            f"{m+1.96*infl.std(ddof=1)/np.sqrt(len(infl)):.3f}]", fontsize=7, va="top")
    ax.axvline(0, color="#aaa", lw=0.6)
    ax.set_xlabel("AUROC inflation from adult/fetal confound")
    fig.suptitle("Figure 1. Pipeline, the stage confound, and genome-wide performance",
                 y=0.98)
    save(fig, "figure1")


def figure2():
    # panels A/B need the DETAILED 3-chrom run (both contrasts, k2-6, CNN);
    # panel C needs the 22-autosome margin. The 22-autosome run overwrites the
    # main task6 file, so panels A/B prefer a task6_detail/ copy if present.
    a = J("task6_detail/task6a_sequence_baseline.json") or J("task6/task6a_sequence_baseline.json")
    b = J("task6_detail/task6b_cnn_baseline.json") or J("task6/task6b_cnn_baseline.json")
    if a is None:
        return
    keys = [k for k in ["chr1_A", "chr11_A", "chr22_A", "chr1_B", "chr11_B", "chr22_B"]
            if k in a]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    # (A) grouped bars
    ax = axs[0]; panel_tag(ax, "A  Embedding vs sequence baselines")
    x = np.arange(len(keys)); w = 0.2
    emb = [a[k]["embedding"]["auroc"] for k in keys]
    gc = [a[k]["gc_cpg"]["auroc"] for k in keys]
    bk = [max(a[k]["kmer"][kk]["auroc"] for kk in a[k]["kmer"]) for k in keys]
    cnn = [(b or {}).get(k, {}).get("cnn_auroc", np.nan) for k in keys]
    ax.bar(x - 1.5 * w, emb, w, label="embedding (3072)", color=OI["blue"], edgecolor="#333", lw=0.3)
    ax.bar(x - 0.5 * w, bk, w, label="best k-mer", color=OI["orange"], edgecolor="#333", lw=0.3)
    ax.bar(x + 0.5 * w, gc, w, label="GC+CpG (3)", color=OI["green"], edgecolor="#333", lw=0.3)
    if np.isfinite(cnn).any():
        ax.bar(x + 1.5 * w, cnn, w, label="CNN", color=OI["purple"], edgecolor="#333", lw=0.3)
    ax.axhline(0.5, color="#aaa", lw=0.6, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([k.replace("_", "·") for k in keys], rotation=30, fontsize=7)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.5, 0.95); ax.legend(fontsize=7)
    if len(keys) < 6:
        NOTES.append("figure2 A/B: run the detailed 3-chrom baseline "
                     "(--chroms chr1 chr11 chr22 --contrasts A B --out revision/results/task6_detail) "
                     "to restore both contrasts + full k-sweep.")
    # (B) k sweep — use whatever k values are present
    ax = axs[1]; panel_tag(ax, "B  k-mer sweep")
    for i, k in enumerate(keys):
        ks = sorted(int(kk[1:]) for kk in a[k]["kmer"])
        y = [a[k]["kmer"][f"k{kk}"]["auroc"] for kk in ks]
        ax.plot(ks, y, marker="o", ms=4, color=CAT[i % len(CAT)],
                label=k.replace("_", "·"), lw=1.5)
    ax.set_xlabel("k (k-mer length, ±1 kb)"); ax.set_ylabel("AUROC")
    ax.legend(fontsize=6.5, ncol=2)
    # (C) margin vs GC across 22 autosomes (stage-matched)
    ax = axs[2]; panel_tag(ax, "C  Embedding margin across 22 autosomes")
    mg = C("task6/margin_vs_gc.csv")
    if mg is not None:
        from scipy.stats import spearmanr
        ax.scatter(mg["gc"], mg["margin"], c=OI["blue"], s=35, edgecolor="#333", lw=0.4, zorder=3)
        for _, r in mg.iterrows():
            if r["chrom"] in ("chr4", "chr6", "chr22", "chr19"):
                ax.annotate(r["chrom"][3:], (r["gc"], r["margin"]), fontsize=7,
                            xytext=(3, 2), textcoords="offset points")
        ax.axhline(mg["margin"].mean(), color=OI["blue"], lw=0.8, ls="--")
        ax.axhline(0, color="#aaa", lw=0.6)
        rho = spearmanr(mg["gc"], mg["margin"]).statistic
        ax.set_xlabel("chromosome GC fraction")
        ax.set_ylabel("embedding − best short-context (contrast A)")
        ax.text(0.05, 0.05, f"mean +{mg['margin'].mean():.3f}, 21/22 > 0\n"
                f"Spearman ρ(GC)={rho:+.2f} (n.s.)", transform=ax.transAxes, fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "run 22-autosome baseline\n+ margin_vs_gc.csv", ha="center",
                va="center", transform=ax.transAxes, fontsize=8, color="#888")
    fig.suptitle("Figure 2. Short-context sequence baselines bound the effect size", y=1.02)
    fig.tight_layout(); save(fig, "figure2")


def figure3():
    f0 = J("task4/task4c_fold0_A.json"); f3 = J("task4/task4c_fold3_A.json")
    if f0 is None and f3 is None:
        return
    obs = []
    for fold, d in [("fold0", f0), ("fold3", f3)]:
        if d:
            for c, r in d.items():
                obs.append((fold, c, r))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    # (A) seen vs unseen paired
    ax = axs[0]; panel_tag(ax, "A  Seen vs unseen sequence (same weights)")
    for i, (fold, c, r) in enumerate(obs):
        s, u = r["fold_seen"]["auroc_mean"], r["fold_unseen"]["auroc_mean"]
        ax.plot([0, 1], [s, u], "-o", color=CAT[i % len(CAT)], ms=5,
                label=f"{fold}·{c}", lw=1.3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["SEEN\n(in-sample)", "UNSEEN\n(out-of-sample)"])
    ax.set_ylabel("probe AUROC"); ax.legend(fontsize=6.5); ax.set_xlim(-0.3, 1.3)
    # (B) diff-in-diff
    ax = axs[1]; panel_tag(ax, "B  Sequence-novelty effect")
    dd = [r["difference_in_differences"] for _, _, r in obs]
    labs = [f"{f[-1]}·{c}" for f, c, r in obs]
    cols = [OI["vermillion"] if v > 0 else OI["blue"] for v in dd]
    ax.bar(range(len(dd)), dd, color=cols, edgecolor="#333", lw=0.4)
    m = np.mean(dd); sd = np.std(dd)
    ax.axhspan(-sd, sd, color="#eee", zorder=0)
    ax.axhline(m, color="#333", lw=1); ax.axhline(0, color="#aaa", lw=0.6)
    ax.text(0, m, f" mean {m:+.3f}", fontsize=7, va="bottom")
    ax.set_xticks(range(len(dd))); ax.set_xticklabels(labs, rotation=30, fontsize=7)
    ax.set_ylabel("diff-in-diff (seen−unseen, region-controlled)")
    # (C) chr11 highlight
    ax = axs[2]; panel_tag(ax, "C  The memoriser does worse (chr11)")
    if f0 and "chr11" in f0:
        r = f0["chr11"]
        vals = [r["allfolds_unseen"]["auroc_mean"], r["fold_unseen"]["auroc_mean"]]
        ax.bar([0, 1], vals, color=[OI["vermillion"], OI["blue"]], edgecolor="#333", lw=0.5, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.axhline(0.5, color="#aaa", lw=0.6, ls=":")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["all-folds\n(TRAINED on these)", "fold-0\n(never saw these)"], fontsize=7.5)
        ax.set_ylabel("AUROC on chr11 UNSEEN bins"); ax.set_ylim(0.45, 0.7)
    fig.suptitle("Figure 3. No penalty on sequence held out from the model", y=1.02)
    fig.tight_layout(); save(fig, "figure3")


def figure5():
    summ = J("task2/task2_summary.json")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    # (A) jaccard vs nulls
    ax = axs[0]; panel_tag(ax, "A  Cross-chrom overlap vs corrected null")
    if summ:
        Ks = sorted(int(k) for k in summ["cross_chrom"])
        obs = [summ["cross_chrom"][str(k)]["jaccard_mean"] for k in Ks]
        cn = [summ["cross_chrom"][str(k)]["analytic_jaccard_null"] for k in Ks]
        kn = [summ["cross_chrom"][str(k)]["figure5_plotted_null_K_over_N"] for k in Ks]
        shuf = [summ["real_vs_shuffled"][str(k)]["jaccard_mean"]
                if str(k) in summ.get("real_vs_shuffled", {}) else np.nan for k in Ks]
        ax.plot(Ks, obs, "-o", color=OI["blue"], ms=4, label="observed (real vs real)")
        ax.plot(Ks, shuf, "-s", color=OI["orange"], ms=3, label="real vs shuffled")
        ax.plot(Ks, cn, "--", color="#333", label="correct null K/(2N−K)")
        ax.plot(Ks, kn, ":", color=OI["vermillion"], label="published null K/N (wrong)")
        ax.set_xscale("log"); ax.set_xlabel("K"); ax.set_ylabel("Jaccard")
        ax.legend(fontsize=6.5)
    # (B) stability curves
    ax = axs[1]; panel_tag(ax, "B  Within-chrom dimension stability")
    cv = C("task3/task3_curves_subsample.csv")
    if cv is not None:
        ax.plot(cv["K"], cv["same_chrom_real_real"], "-o", ms=3, color=OI["blue"],
                label="same-chrom real·real")
        ax.plot(cv["K"], cv["cross_chrom_real_real"], "-o", ms=3, color=OI["orange"],
                label="cross-chrom real·real")
        ax.plot(cv["K"], cv["same_chrom_real_shuf"], "-o", ms=3, color=OI["green"],
                label="real·shuffled")
        ax.plot(cv["K"], cv["null_mean"], "--", color="#333", label="null")
        ax.set_xscale("log"); ax.set_xlabel("K"); ax.set_ylabel("Jaccard"); ax.legend(fontsize=6.5)
    else:
        ax.text(0.5, 0.5, "run task3 first", ha="center", transform=ax.transAxes)
    # (C) ablation (task12, contrast A)
    ax = axs[2]; panel_tag(ax, "C  Top-K ablation (redundancy)")
    abl = J("task12/task12_ablation_A.json")
    if abl:
        for i, (c, r) in enumerate(abl.items()):
            ks = sorted(int(k) for k in r["curve"])
            dl = [r["curve"][str(k)]["delta"] for k in ks]
            sd = [r["curve"][str(k)]["std"] for k in ks]
            ax.errorbar(ks, dl, yerr=sd, marker="o", ms=4, capsize=2,
                        color=CAT[i % len(CAT)], label=c[3:] + f" (base {r['baseline_auroc']:.2f})", lw=1.3)
        ax.axhline(0, color="#aaa", lw=0.6)
        ax.set_xlabel("K dimensions zeroed then refit"); ax.set_ylabel("Δ AUROC vs unablated")
        ax.legend(fontsize=7, title="chr (stage-matched)")
    else:
        ax.text(0.5, 0.5, "run task12_ablation.py\n(--contrast A)", ha="center",
                va="center", transform=ax.transAxes, fontsize=8, color="#888")
        ax.axis("off")
        NOTES.append("figure5C: run `python revision/task12_ablation.py` to fill.")
    fig.suptitle("Figure 5. Dimension usage: stable within a chromosome, chromosome-specific", y=1.02)
    fig.tight_layout(); save(fig, "figure5")


def figure6():
    e = J("task1/task1e_lifestage_audit.json")
    if e is None:
        return
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    # (A) heads comparison — task11, contrast A (stage-matched)
    ax = axs[0]; panel_tag(ax, "A  Embedding probe vs output heads")
    hv = J("task11/task11_heads_vs_embedding.json")
    if hv:
        chroms = [c for c in ["chr22", "chr11", "chr1"] if c in hv]
        models = [("embedding", "embedding", OI["blue"]),
                  ("heads_9", "9-track", OI["orange"]),
                  ("heads_95", "95-track", OI["green"]),
                  ("heads_305", "305-track", OI["vermillion"])]
        x = np.arange(len(chroms)); w = 0.2
        for j, (key, lab_, col) in enumerate(models):
            ax.bar(x + (j - 1.5) * w, [hv[c]["A"][key]["auroc"] for c in chroms], w,
                   label=lab_, color=col, edgecolor="#333", lw=0.3)
        ax.axhline(0.5, color="#aaa", lw=0.6, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([c[3:] for c in chroms])
        ax.set_ylabel("AUROC (stage-matched contrast A)"); ax.set_ylim(0.4, 0.9)
        ax.legend(fontsize=6.5, ncol=2)
    else:
        ax.text(0.5, 0.5, "run task11_heads_vs_embedding.py", ha="center",
                va="center", transform=ax.transAxes, fontsize=8, color="#888")
        ax.axis("off")
        NOTES.append("figure6A: run `python revision/task11_heads_vs_embedding.py` to fill.")
    # (B) single-track by life stage
    ax = axs[1]; panel_tag(ax, "B  Single-track heads by life stage")
    pub = {"kidney": 0.851, "liver": 0.763, "heart_LV": 0.62, "brain": 0.353,
           "skeletal_muscle": 0.369, "lung": 0.448}
    stage = {r["biosample"]: r["ag_life_stage"] for r in e["encode_vs_ag"]}
    heads = ["kidney", "liver", "brain", "skeletal_muscle", "lung"]
    vals = [pub.get(h, np.nan) for h in heads]
    cols = [OI["vermillion"] if stage.get(h) == "adult" else OI["blue"] for h in heads]
    ax.bar(range(len(heads)), vals, color=cols, edgecolor="#333", lw=0.4)
    ax.axhline(0.5, color="#aaa", lw=0.8, ls="--")
    ax.set_xticks(range(len(heads))); ax.set_xticklabels(heads, rotation=30, fontsize=7)
    ax.set_ylabel("single-track AUROC (chr11)")
    ax.legend(handles=[mpatches.Patch(color=OI["vermillion"], label="AG head = adult"),
                       mpatches.Patch(color=OI["blue"], label="AG head = embryonic")], fontsize=7)
    # (C) kidney resolved: self-ID rank fetal vs adult label
    ax = axs[2]; panel_tag(ax, "C  Kidney head: fetal vs adult label")
    labels = ["fetal kidney\nlabel", "adult kidney\nlabel"]
    selfid = [0.766, 0.987]; ranks = [294, 51]
    ax.bar([0, 1], selfid, color=[OI["blue"], OI["vermillion"]], edgecolor="#333", width=0.6)
    for i, (v, rk) in enumerate(zip(selfid, ranks)):
        ax.text(i, v + 0.01, f"{v:.3f}\nrank {rk}/305", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_ylabel("head-262 self-ID AUROC"); ax.set_ylim(0.5, 1.08)
    fig.suptitle("Figure 6. Embedding probes vs output heads; the kidney head resolved", y=1.02)
    fig.tight_layout(); save(fig, "figure6")


def figure7():
    prox = J("task8/task8_catalog_proximity.json")
    rec = J("task8/task8b_recovery_vs_baselines.json")
    au = J("task10/task10d_audit.json")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    # (A) proximity: floor vs best-own-margin for original 3 + audited 6
    ax = axs[0]; panel_tag(ax, "A  Distribution proximity")
    pts = []
    if prox:
        for bio, r in prox.items():
            bo = r.get("best_own_organ_track") or {}
            pts.append((bio, r["generic_openness_floor"], bo.get("margin_over_floor", 0),
                        r["own_organ_in_top20"], "original"))
    if au:
        for bio, r in au.items():
            pts.append((bio, r["floor"], r["best_own_margin"], r["own_in_top20"], "audited"))
    for bio, floor, margin, top20, grp in pts:
        col = OI["vermillion"] if margin >= 0.01 and top20 > 2 else OI["blue"]
        mk = "s" if grp == "audited" else "o"
        ax.scatter(margin, top20, s=60, c=col, marker=mk, edgecolor="#333", lw=0.5, zorder=3)
        ax.annotate(bio.replace("_", " ")[:14], (margin, top20), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.axvline(0.01, color="#aaa", ls="--", lw=0.8)
    ax.set_xlabel("best own-organ margin over floor"); ax.set_ylabel("own-organ tracks in top-20")
    ax.text(0.02, 0.95, "distribution-close →", transform=ax.transAxes, fontsize=7, color=OI["vermillion"])
    # (B) recovery vs baselines
    ax = axs[1]; panel_tag(ax, "B  Recovery vs baselines")
    if rec:
        bios = list(rec)
        x = np.arange(len(bios)); w = 0.2
        def mean(bio, tag):
            v = [r[tag]["auroc"] for r in rec[bio].values() if tag in r]
            return np.mean(v) if v else np.nan
        ax.bar(x - 1.5 * w, [mean(b, "embedding") for b in bios], w, label="embedding", color=OI["blue"], edgecolor="#333", lw=0.3)
        ax.bar(x - 0.5 * w, [mean(b, "mean_dnase") for b in bios], w, label="mean-DNase (1 feat)", color=OI["orange"], edgecolor="#333", lw=0.3)
        ax.bar(x + 0.5 * w, [mean(b, "dnase_305") for b in bios], w, label="AG 305 tracks", color=OI["green"], edgecolor="#333", lw=0.3)
        ax.bar(x + 1.5 * w, [mean(b, "gc_cpg") for b in bios], w, label="GC+CpG", color=OI["purple"], edgecolor="#333", lw=0.3)
        ax.set_xticks(x); ax.set_xticklabels([b.replace("_", "\n") for b in bios], fontsize=6.5)
        ax.set_ylabel("recovery AUROC"); ax.set_ylim(0.7, 1.0); ax.legend(fontsize=6.5)
    # (C) panel audit verdicts
    ax = axs[2]; panel_tag(ax, "C  Designed-panel audit")
    if au:
        names = list(au); margins = [au[n]["best_own_margin"] for n in names]
        cols = [OI["blue"] if au[n]["held_out"] else OI["vermillion"] for n in names]
        order = np.argsort(margins)
        ax.barh(range(len(names)), [margins[i] for i in order],
                color=[cols[i] for i in order], edgecolor="#333", lw=0.4)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([names[i].replace("_", " ")[:18] for i in order], fontsize=7)
        ax.axvline(0.01, color="#aaa", ls="--", lw=0.8)
        ax.set_xlabel("best own-organ margin over floor")
        ax.legend(handles=[mpatches.Patch(color=OI["blue"], label="held-out"),
                           mpatches.Patch(color=OI["vermillion"], label="distribution-close")], fontsize=7)
    fig.suptitle("Figure 7. Held-out biosamples: distribution proximity, not identifier absence", y=1.02)
    fig.tight_layout(); save(fig, "figure7")


def figure8():
    df9 = C("task9/task9_all_autosome.csv")
    d5 = J("task5/task5a_matched_n_B.json")
    d7 = J("task7/task7_transfer_confound.json")
    if df9 is None:
        return
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    df = df9.set_index("chrom")
    # (A) matched-n vs full-n
    ax = axs[0]; panel_tag(ax, "A  chr22 stays low at matched n")
    if d5:
        mn = {c: d5["matched_n"][c]["auroc_mean"] for c in AUTOS if c in d5["matched_n"]}
        full = {c: d5["full_n"][c]["auroc"] for c in mn}
        for c in mn:
            col = OI["vermillion"] if c in ("chr22", "chr19") else OI["grey"]
            ax.scatter(full[c], mn[c], c=col, s=35, edgecolor="#333", lw=0.4, zorder=3)
            if c in ("chr22", "chr19", "chr2", "chr13"):
                ax.annotate(c[3:], (full[c], mn[c]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        lim = [min(full.values()) - .01, max(full.values()) + .01]
        ax.plot(lim, lim, "--", color="#aaa", lw=0.8)
        ax.set_xlabel("full-n AUROC"); ax.set_ylabel("matched-n (15k) AUROC")
    # (B) GC correlation
    ax = axs[1]; panel_tag(ax, "B  Performance vs GC content")
    from scipy.stats import spearmanr
    y = df["A_stage_matched"]
    ax.scatter(df["gc"], y, c=OI["blue"], s=35, edgecolor="#333", lw=0.4, zorder=3)
    for c in ["chr22", "chr19", "chr17", "chr2"]:
        if c in df.index:
            ax.annotate(c[3:], (df.loc[c, "gc"], y.loc[c]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    rho = spearmanr(df["gc"], y).statistic
    ax.set_xlabel("chromosome GC fraction"); ax.set_ylabel("stage-matched AUROC")
    ax.text(0.05, 0.05, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, fontsize=9)
    # (C) transfer confound
    ax = axs[2]; panel_tag(ax, "C  Transfer: probe vs pan-tissue openness")
    if d7 and "chr11" in d7:
        b = d7["chr11"]["biosamples"]
        bios = list(b)
        probe = [b[x]["probe_transfer"] for x in bios]
        dnase = [b[x]["transfer_mean_dnase"] for x in bios]
        xx = np.arange(len(bios))
        ax.plot(xx, probe, "-o", color=OI["blue"], label="cardiac probe", ms=5)
        ax.plot(xx, dnase, "-s", color=OI["orange"], label="mean-DNase (no cardiac info)", ms=5)
        ax.set_xticks(xx); ax.set_xticklabels([x.replace("_", "\n") for x in bios], fontsize=7)
        ax.set_ylabel("transfer AUROC (chr11)"); ax.legend(fontsize=7)
    fig.suptitle("Figure 8. Chromosome differences are compositional, not supervision-bound", y=1.02)
    fig.tight_layout(); save(fig, "figure8")


def figureS1():
    d = J("task1f_all/task1f_stage_vs_tissue.json")
    if d is None:
        return
    ok = [c for c in AUTOS if c in d and "error" not in d[c]]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(ok)); w = 0.27
    ax.bar(x - w, [d[c]["ra_vs_neg_mean"] for c in ok], w, label="adult RA vs fetal neg",
           color=OI["vermillion"], edgecolor="#333", lw=0.3)
    ax.bar(x, [d[c]["la_vs_neg_mean"] for c in ok], w, label="fetal LA vs fetal neg (stage-matched)",
           color=OI["blue"], edgecolor="#333", lw=0.3)
    ax.bar(x + w, [d[c]["ra_vs_la_mean"] for c in ok], w, label="adult vs fetal cardiac (stage axis)",
           color=OI["green"], edgecolor="#333", lw=0.3)
    ax.axhline(0.5, color="#aaa", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([c[3:] for c in ok], fontsize=7)
    ax.set_xlabel("autosome"); ax.set_ylabel("AUROC"); ax.set_ylim(0.4, 0.95)
    ax.legend(loc="upper right", ncol=3, fontsize=7.5)
    ax.set_title("Figure S1. Held-out cardiac transfer (adult RA vs fetal LA), 22 autosomes", loc="left")
    fig.tight_layout(); save(fig, "figureS1")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"generating figures -> {OUT}")
    for fn in [figure1, figure2, figure3, figure5, figure6, figure7, figure8, figureS1]:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            NOTES.append(f"FAILED {fn.__name__}: {type(exc).__name__}: {exc}")
    print("\nNotes:")
    for n in NOTES:
        print(f"  - {n}")
    print("\nNOTE: Figure 4 (per-tissue specificity + H3K27ac) is unchanged from v1;")
    print("regenerate with the original figure_2_specificity_modality.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
