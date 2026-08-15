#!/usr/bin/env python
"""Task 10c — fetch peaks + build labels for the APPROVED designed panel.

Approved panel (6 biosamples):
  1. cardiovascular progenitor cell  CL:0002664    -- 2nd developmental progenitor
  2. NCI-H446                         EFO:0002293   -- 2nd small-cell lung line
  3. Kasumi-1                         EFO:0006607   -- AML/blood (different-tissue cancer)
  4. vagina                           UBERON:0000996 -- novel organ system
  5. activated CD4+ T cell            CL:0000896    -- novel functional STATE (high n)
  6. amygdala                         UBERON:0001876 -- POSITIVE CONTROL, expected to
                                                       FAIL the audit (brain, distribution-
                                                       close to in-catalog basal ganglia)

Resolves each to a representative released GRCh38 DNase narrowPeak on ENCODE,
downloads it (genome-wide), and builds per-bin peak labels on chr1/chr11/chr22
against the DNase-predict-tensor bins (so the distribution audit, task10d, can run
with no new AG inference).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib.bed_utils import load_intervals, overlaps_any_fast, restrict_bed_to_chrom

ENCODE = "https://www.encodeproject.org"
ASSEMBLY = "GRCh38"
DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
RAW = DATA_ROOT / "peaks_panel" / "raw"
CHROMS = ["chr22", "chr11", "chr1"]

PANEL = {
    "cardiovascular_progenitor": {"term": "cardiovascular progenitor cell",
                                  "curie": "CL:0002664"},
    "nci_h446": {"term": "NCI-H446", "curie": "EFO:0002293"},
    "kasumi_1": {"term": "Kasumi-1", "curie": "EFO:0006607"},
    "vagina": {"term": "vagina", "curie": "UBERON:0000996"},
    "activated_cd4_t_cell": {"term": "activated CD4-positive, alpha-beta T cell",
                             "curie": "CL:0000896"},
    "amygdala": {"term": "amygdala", "curie": "UBERON:0001876"},
}


def get(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = requests.get(url, params=params,
                             headers={"accept": "application/json"}, timeout=180)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException:
            if i == tries - 1:
                return None
            time.sleep(2 ** i)
    return None


def pick_experiment(term, curie):
    """Return (exp_acc, file_acc, href) for a released GRCh38 DNase narrowPeak."""
    j = get(f"{ENCODE}/search/",
            [("type", "Experiment"), ("assay_title", "DNase-seq"),
             ("biosample_ontology.term_name", term), ("status", "released"),
             ("files.assembly", ASSEMBLY), ("format", "json"), ("limit", "all"),
             ("field", "accession"), ("field", "biosample_ontology.term_id")])
    exps = [e for e in (j or {}).get("@graph", [])
            if (e.get("biosample_ontology") or {}).get("term_id") == curie]
    for e in exps:
        d = get(f"{ENCODE}/experiments/{e['accession']}/?frame=embedded")
        if not d:
            continue
        best = None
        for f in d.get("files", []):
            if (f.get("assembly") == ASSEMBLY and f.get("status") == "released"
                    and (f.get("output_type") or "").lower() in
                    ("peaks", "optimal idr thresholded peaks",
                     "pseudoreplicated idr thresholded peaks")
                    and f.get("file_format") in ("bed", None)):
                score = (f.get("preferred_default", False),
                         (f.get("output_type") or "") == "peaks")
                if best is None or score > best[0]:
                    best = (score, f)
        if best:
            f = best[1]
            return e["accession"], f["accession"], ENCODE + f["href"]
    return None, None, None


def download(name, href, file_acc):
    dest = RAW / f"{name}_{file_acc}.bed.gz"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(href, stream=True, timeout=300)
    r.raise_for_status()
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        for c in r.iter_content(1 << 20):
            fh.write(c)
    tmp.replace(dest)
    return dest


def main():
    manifest = {}
    for name, info in PANEL.items():
        print(f"\n{name} ({info['curie']})")
        exp, facc, href = pick_experiment(info["term"], info["curie"])
        if not exp:
            print(f"  NO released GRCh38 narrowPeak found -- SKIP")
            manifest[name] = {**info, "status": "no_peaks"}
            continue
        bed = download(name, href, facc)
        print(f"  {exp} / {facc} -> {bed.name} ({bed.stat().st_size/1e6:.1f} MB)")

        # build per-bin labels on chr1/chr11/chr22 against predict-tensor bins
        for chrom in CHROMS:
            pp = DATA_ROOT / chrom / "predict" / f"{chrom}_dnase_128bp.parquet"
            binmeta = pq.read_table(pp, columns=["bin_id", "start", "end"]).to_pandas()
            cdir = DATA_ROOT / chrom / "peaks_panel" / "chrom"
            cdir.mkdir(parents=True, exist_ok=True)
            cbed = cdir / f"{name}.bed"
            n = restrict_bed_to_chrom(bed, chrom, cbed)
            ivs = load_intervals(cbed)
            inpk = overlaps_any_fast(binmeta["start"].values.astype(np.int64),
                                     binmeta["end"].values.astype(np.int64), ivs)
            lab = binmeta[["bin_id"]].copy()
            lab[f"{name}_peak"] = inpk
            lp = DATA_ROOT / chrom / "labels" / f"{chrom}_{name}_panel_labels.parquet"
            lab.to_parquet(lp, index=False)
            print(f"    {chrom}: {n} peaks, {int(inpk.sum())} bins in peak -> {lp.name}")
        manifest[name] = {**info, "experiment": exp, "file": facc,
                          "status": "ok"}

    out = DATA_ROOT / "peaks_panel" / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {out}")
    print("NEXT: task10d_audit_panel.py — distribution audit on each biosample.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
