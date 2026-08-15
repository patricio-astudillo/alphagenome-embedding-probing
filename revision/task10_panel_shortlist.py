#!/usr/bin/env python
"""Task 10 — designed held-out-biosample panel: SHORTLIST search (does not run
the probe; proposes candidates for approval).

The current three held-out biosamples were chosen to span biosample TYPE. Task 8
showed that was the wrong axis: substantia nigra turned out effectively
in-distribution (adjacent basal ganglia in-catalog), so type-spread did not control
for what mattered. The redesign is built around CONTRASTS, each candidate audited
for distribution proximity before we commit.

Four contrast structures (all four requested):
  1. LINEAGE progenitor->mature series (cardiac): progenitor / cardiomyocyte /
     adult ventricle. Replicates-or-retracts the developmental interpretation
     (Tasks 0+7 gutted it; it rests on ONE biosample on ONE chromosome).
  2. SECOND CANCER line, different tissue of origin than NCI-H510A: separate
     'cancer chromatin' from 'NCI-H510A quirk'.
  3. SECOND out-of-catalog PRIMARY TISSUE in a new organ system, genuinely held out
     (unlike substantia nigra).
  4. ADULT/FETAL stage-matched pair, both out-of-catalog: tests the Task-0 stage
     confound in the held-out setting.

This script: search ENCODE DNase-seq for curated candidate terms, resolve each to
its ontology CURIE, check ABSENCE from AG's 305-track DNase catalog, and pre-screen
annotation proximity (nearest catalog entry by organ keyword). Output = a ranked
shortlist. The full distribution-proximity audit (task8-style, needs AG predictions
on the candidate's peaks) runs only after the shortlist is approved.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import requests

ENCODE = "https://www.encodeproject.org"
ASSEMBLY = "GRCh38"
AG_META = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac/track_metadata/"
               "track_metadata_dnase.json")

# Curated candidate biosample term names per contrast category. These are SEARCH
# terms; the script reports which actually have GRCh38 DNase peaks and are absent
# from AG's catalog.
CANDIDATES = {
    "1_cardiac_lineage": [
        "cardiac muscle cell", "cardiac myocyte", "regular cardiac myocyte",
        "cardiac muscle cell derived from induced pluripotent stem cell",
        "cardiac mesoderm", "cardiac neural crest cell",
        "posterior second heart field", "heart",
    ],
    "2_second_cancer_line": [
        "MCF-7", "HepG2", "Caco-2", "Panc1", "PC-3", "HT-29", "SK-N-SH",
        "SJCRH30", "Karpas-422", "OCI-LY7", "MM.1S", "HCT116", "Daoy",
    ],
    "3_out_of_catalog_primary_tissue": [
        "pancreas", "spleen", "thyroid gland", "stomach", "adrenal gland",
        "esophagus", "prostate gland", "urinary bladder", "gallbladder",
        "thymus", "ovary", "testis", "colon", "small intestine",
    ],
    "4_stage_matched_pair": [
        # tissues with plausible BOTH fetal and adult ENCODE DNase
        "stomach", "adrenal gland", "spleen", "thymus", "pancreas",
        "large intestine", "small intestine", "esophagus",
    ],
}


def get(url, params=None, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, params=params,
                             headers={"accept": "application/json"}, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if i == tries - 1:
                return None
            time.sleep(2 ** i)
    return None


FIELDS = ["accession", "biosample_ontology.term_name",
          "biosample_ontology.term_id", "biosample_ontology.classification",
          "biosample_summary", "replicates.library.biosample.life_stage",
          "replicates.library.biosample.age",
          "replicates.library.biosample.age_units"]


def search(term):
    p = [("type", "Experiment"), ("assay_title", "DNase-seq"),
         ("biosample_ontology.term_name", term), ("status", "released"),
         ("files.assembly", ASSEMBLY), ("format", "json"), ("limit", "all")]
    p += [("field", f) for f in FIELDS]
    j = get(f"{ENCODE}/search/", p)
    return (j or {}).get("@graph", [])


def stage(exp):
    for rep in exp.get("replicates") or []:
        bs = (rep.get("library") or {}).get("biosample") or {}
        if bs.get("life_stage"):
            return bs.get("life_stage"), bs.get("age"), bs.get("age_units")
    return None, None, None


def main():
    ag = json.loads(AG_META.read_text())
    catalog_curies = {(e.get("ontology_curie") or "").strip() for e in ag}
    ag_by_name = [(e["biosample_name"].lower(), e) for e in ag]

    shortlist = {}
    for cat, terms in CANDIDATES.items():
        print(f"\n{'='*100}\n{cat}\n{'='*100}")
        found = {}
        for term in terms:
            for exp in search(term):
                onto = exp.get("biosample_ontology") or {}
                curie = onto.get("term_id")
                tn = onto.get("term_name")
                if not curie:
                    continue
                st, age, units = stage(exp)
                key = (tn, curie)
                found.setdefault(key, {"experiments": [], "classification":
                                       onto.get("classification"),
                                       "stages": Counter()})
                found[key]["experiments"].append(exp["accession"])
                found[key]["stages"][st or "?"] += 1
                found[key]["last_age"] = f"{age} {units}"

        cat_rows = []
        for (tn, curie), info in found.items():
            in_catalog = curie in catalog_curies
            # annotation proximity: catalog entries sharing a name token
            toks = [t for t in tn.lower().replace("-", " ").split() if len(t) > 3]
            near = sorted({e["biosample_name"] for nm, e in ag_by_name
                           if any(t in nm for t in toks)})
            cat_rows.append({
                "term_name": tn, "curie": curie,
                "classification": info["classification"],
                "in_ag_catalog": in_catalog,
                "n_experiments": len(info["experiments"]),
                "example_experiment": info["experiments"][0],
                "stages": dict(info["stages"]),
                "nearest_catalog_by_name": near[:4],
            })
        # prefer: absent from catalog, has experiments, few name-neighbours
        cat_rows.sort(key=lambda r: (r["in_ag_catalog"],
                                     len(r["nearest_catalog_by_name"]),
                                     -r["n_experiments"]))
        for r in cat_rows:
            flag = "IN CATALOG (skip)" if r["in_ag_catalog"] else "absent (candidate)"
            near = ", ".join(r["nearest_catalog_by_name"]) or "none by name"
            stg = ",".join(f"{k}:{v}" for k, v in r["stages"].items())
            print(f"  [{flag:>18s}] {r['term_name'][:30]:<30s} {r['curie']:>16s} "
                  f"{str(r['classification'])[:14]:<14s} nExp={r['n_experiments']:<3d} "
                  f"stages={stg:<16s}")
            if not r["in_ag_catalog"]:
                print(f"       nearest in catalog by name: {near}")
        shortlist[cat] = cat_rows

    out = Path("revision/results/task10"); out.mkdir(parents=True, exist_ok=True)
    (out / "task10_panel_shortlist.json").write_text(json.dumps(shortlist, indent=2))

    print(f"\n{'='*100}\nPROPOSED SHORTLIST (absent from AG catalog, per category)\n{'='*100}")
    for cat, rows in shortlist.items():
        cands = [r for r in rows if not r["in_ag_catalog"] and r["n_experiments"]]
        print(f"\n  {cat}:")
        for r in cands[:4]:
            print(f"    - {r['term_name']} ({r['curie']}, {r['classification']}) "
                  f"stages={r['stages']}  nearest-by-name="
                  f"{r['nearest_catalog_by_name'] or 'none'}")
    print("\n  NEXT: pick per category, then run the task8-style distribution audit")
    print("  on each pick (AG predictions on its peaks vs the openness floor) BEFORE")
    print("  committing -- annotation-absence is necessary but not sufficient (Task 8).")
    print(f"\nwrote {out}/task10_panel_shortlist.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
