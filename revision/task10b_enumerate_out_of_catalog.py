#!/usr/bin/env python
"""Task 10b — enumerate the ENTIRE out-of-catalog DNase universe by set-difference.

task10's term-by-term search found AG's 305-track DNase catalog is nearly
comprehensive for common ENCODE biosamples (MCF-7, HepG2, HCT116, pancreas, spleen,
adrenal, cardiac muscle cell ... all present by exact CURIE). Guessing candidate
terms is the wrong method against a dense catalog.

Rigorous approach: pull EVERY human GRCh38 DNase-seq experiment from ENCODE, get its
biosample ontology CURIE, and SET-DIFFERENCE against the 305 catalog CURIEs. The
remainder is the complete out-of-catalog universe. Then bucket it into the four
contrast categories for the designed panel.

Reports, for each out-of-catalog biosample: term, CURIE, classification, life
stages available (KEY for the stage-matched pair), # experiments, and nearest
catalog entry by name (annotation pre-screen -- distribution audit still required
per Task 8).
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests

ENCODE = "https://www.encodeproject.org"
AG_META = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac/track_metadata/"
               "track_metadata_dnase.json")

FIELDS = ["accession", "biosample_ontology.term_name",
          "biosample_ontology.term_id", "biosample_ontology.classification",
          "biosample_ontology.organ_slims", "biosample_ontology.cell_slims",
          "biosample_summary", "replicates.library.biosample.life_stage"]

CANCER_KW = ["carcinoma", "cancer", "tumor", "leukemia", "lymphoma", "melanoma",
             "sarcoma", "blastoma", "myeloma", "adenocarcinoma"]
CARDIAC_KW = ["cardi", "heart", "myocard", "ventric", "atri", "myoblast",
              "myocyte"]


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


def main():
    ag = json.loads(AG_META.read_text())
    catalog_curies = {(e.get("ontology_curie") or "").strip() for e in ag}
    ag_names = [(e["biosample_name"].lower(), e["biosample_name"]) for e in ag]
    print(f"AG catalog: {len(catalog_curies)} distinct DNase CURIEs")

    print("pulling all human GRCh38 DNase-seq experiments from ENCODE...")
    params = [("type", "Experiment"), ("assay_title", "DNase-seq"),
              ("replicates.library.biosample.donor.organism.scientific_name",
               "Homo sapiens"),
              ("files.assembly", "GRCh38"), ("status", "released"),
              ("format", "json"), ("limit", "all")]
    params += [("field", f) for f in FIELDS]
    j = get(f"{ENCODE}/search/", params)
    graph = (j or {}).get("@graph", [])
    print(f"  {len(graph)} experiments")

    bios = defaultdict(lambda: {"experiments": [], "stages": Counter(),
                                "classification": None, "organ": set()})
    for exp in graph:
        o = exp.get("biosample_ontology") or {}
        curie = o.get("term_id")
        if not curie:
            continue
        b = bios[(o.get("term_name"), curie)]
        b["experiments"].append(exp["accession"])
        b["classification"] = o.get("classification")
        b["organ"].update(o.get("organ_slims") or [])
        for rep in exp.get("replicates") or []:
            st = ((rep.get("library") or {}).get("biosample") or {}).get("life_stage")
            if st:
                b["stages"][st] += 1

    out_of_catalog = {k: v for k, v in bios.items() if k[1] not in catalog_curies}
    print(f"\n  {len(bios)} distinct DNase biosamples on ENCODE; "
          f"{len(out_of_catalog)} are OUT of AG's catalog\n")

    def nearest(term):
        toks = [t for t in term.lower().replace("-", " ").split() if len(t) > 3]
        return sorted({disp for nm, disp in ag_names
                       if any(t in nm for t in toks)})[:3]

    # bucket into the four contrast categories
    buckets = {"1_cardiac_lineage": [], "2_cancer_line": [],
               "3_primary_tissue": [], "4_stage_matched_pair": []}
    rows = []
    for (term, curie), v in out_of_catalog.items():
        cls = (v["classification"] or "").lower()
        stages = dict(v["stages"])
        row = {"term": term, "curie": curie, "classification": v["classification"],
               "n_exp": len(v["experiments"]), "stages": stages,
               "organ": sorted(v["organ"]), "example": v["experiments"][0],
               "nearest_catalog_by_name": nearest(term)}
        rows.append(row)
        tl = term.lower()
        if any(k in tl for k in CARDIAC_KW):
            buckets["1_cardiac_lineage"].append(row)
        if "line" in cls and any(k in tl for k in CANCER_KW):
            buckets["2_cancer_line"].append(row)
        if cls == "tissue":
            buckets["3_primary_tissue"].append(row)
        if len({s for s in stages if s in ("adult", "embryonic")}) >= 2:
            buckets["4_stage_matched_pair"].append(row)

    out = Path("revision/results/task10"); out.mkdir(parents=True, exist_ok=True)
    (out / "task10b_out_of_catalog.json").write_text(json.dumps(
        {"n_total_encode_dnase_biosamples": len(bios),
         "n_out_of_catalog": len(out_of_catalog),
         "all_out_of_catalog": rows, "buckets": buckets}, indent=2))

    for cat, items in buckets.items():
        items.sort(key=lambda r: (len(r["nearest_catalog_by_name"]), -r["n_exp"]))
        print(f"\n{'='*98}\n{cat}   ({len(items)} out-of-catalog candidates)\n{'='*98}")
        for r in items[:12]:
            stg = ",".join(f"{k}:{v}" for k, v in r["stages"].items()) or "?"
            near = ", ".join(r["nearest_catalog_by_name"]) or "NONE by name"
            print(f"  {r['term'][:34]:<34s} {r['curie']:>16s} "
                  f"{str(r['classification'])[:12]:<12s} nExp={r['n_exp']:<3d} "
                  f"stages=[{stg}]")
            print(f"       organ={r['organ']}  nearest-in-catalog={near}")

    print(f"\nwrote {out}/task10b_out_of_catalog.json")
    print("\nNEXT: I pick per category from this definitive list; then each pick")
    print("gets the task8-style distribution audit before committing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
