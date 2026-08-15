#!/usr/bin/env python
"""Fill the empty cell of the 2x2: find ADULT non-cardiac DNase biosamples.

Task 1e established the design flaw:

                    adult                     embryonic
    cardiac         LV(40y), RV(66y) TRAIN    LA(101d) held-out
                    RA(51y) held-out
    non-cardiac     ---- EMPTY ----           liver(59d), brain(105d),
                                              kidney(80d), skm(113d),
                                              lung(112d)   ALL NEGATIVES

Every positive is adult, every negative is fetal, so tissue and developmental
stage cannot be separated by the training contrast. The fix is to fill the empty
cell with ADULT non-cardiac tissue, enabling a stage-matched (adult-vs-adult)
cardiac contrast.

SEARCH ONLY -- downloads nothing, changes nothing. Uses the pipeline's own
file-selection rule (lib/encode_api.find_default_narrowpeak) so the adult panel is
chosen on identical criteria to the existing fetal panel.

Reports, per organ system, EVERY life stage found (so an empty result is
diagnosable rather than mysterious), and for adult hits whether AlphaGenome has a
DNase head for that exact CURIE.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib.encode_api import find_default_narrowpeak  # noqa: E402

ENCODE = "https://www.encodeproject.org"
ASSEMBLY = "GRCh38"
AG_META = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac/track_metadata/"
               "track_metadata_dnase.json")

TARGETS = {
    "liver":           ["liver", "right lobe of liver"],
    "brain":           ["brain", "cerebellum", "temporal lobe", "frontal cortex",
                        "caudate nucleus", "putamen", "angular gyrus",
                        "middle frontal area 46", "posterior cingulate cortex"],
    "kidney":          ["kidney", "left kidney", "right kidney", "renal cortex"],
    "skeletal_muscle": ["muscle of trunk", "gastrocnemius medialis",
                        "muscle of leg", "skeletal muscle tissue", "psoas muscle",
                        "muscle of arm", "rectus abdominis"],
    "lung":            ["lung", "upper lobe of left lung", "left lung",
                        "right lung"],
}

SEARCH_FIELDS = [
    "accession", "biosample_ontology.term_name", "biosample_ontology.term_id",
    "biosample_summary",
    "replicates.library.biosample.life_stage",
    "replicates.library.biosample.age",
    "replicates.library.biosample.age_units",
]


def get(url, params=None, tries=4):
    """ENCODE 504s intermittently on heavy queries; retry with backoff."""
    for i in range(tries):
        try:
            r = requests.get(url, params=params,
                             headers={"accept": "application/json"}, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code in (500, 502,
                                                                     503, 504):
                if i == tries - 1:
                    print(f"      [give up after {tries} tries: {url}]")
                    return None
                time.sleep(2 ** i)
                continue
            raise
        except requests.exceptions.RequestException:
            if i == tries - 1:
                return None
            time.sleep(2 ** i)
    return None


def search(term):
    params = [("type", "Experiment"), ("assay_title", "DNase-seq"),
              ("biosample_ontology.term_name", term), ("status", "released"),
              ("files.assembly", ASSEMBLY), ("format", "json"), ("limit", "all")]
    params += [("field", f) for f in SEARCH_FIELDS]
    j = get(f"{ENCODE}/search/", params)
    return (j or {}).get("@graph", [])


def stage_of(exp):
    for rep in exp.get("replicates") or []:
        bs = (rep.get("library") or {}).get("biosample") or {}
        if bs.get("life_stage"):
            return (bs["life_stage"], bs.get("age"), bs.get("age_units"))
    return (None, None, None)


def main():
    ag = json.loads(AG_META.read_text())
    ag_by_curie = {}
    for e in ag:
        ag_by_curie.setdefault((e.get("ontology_curie") or "").strip(), []).append(e)

    out = {}
    for organ, terms in TARGETS.items():
        print(f"\n{'='*100}\n{organ.upper()}\n{'='*100}")
        stages = Counter()
        adults, seen = [], set()

        for term in terms:
            exps = search(term)
            if not exps:
                continue
            for exp in exps:
                acc = exp["accession"]
                if acc in seen:
                    continue
                seen.add(acc)
                st, age, units = stage_of(exp)
                stages[st or "unknown"] += 1
                if st != "adult":
                    continue
                onto = exp.get("biosample_ontology") or {}
                adults.append({
                    "organ": organ, "experiment": acc,
                    "term_name": onto.get("term_name"),
                    "curie": onto.get("term_id"),
                    "life_stage": st, "age": f"{age} {units}",
                    "summary": exp.get("biosample_summary"),
                })

        print(f"  life stages across {sum(stages.values())} DNase experiments: "
              f"{dict(stages)}")
        if not adults:
            print("  -> NO ADULT experiments for this organ system")
            out[organ] = []
            continue

        # only now fetch the heavy record, and only for adult hits
        keep = []
        for a in adults:
            d = get(f"{ENCODE}/experiments/{a['experiment']}/?frame=embedded")
            if d is None:
                print(f"  {a['experiment']}  (detail fetch failed, skipping)")
                continue
            f = find_default_narrowpeak(d, assembly=ASSEMBLY)
            if not f:
                continue
            hit = ag_by_curie.get(a["curie"], [])
            a.update({"file": f.get("accession"),
                      "output_type": f.get("output_type"),
                      "ag_head": bool(hit),
                      "ag_track_index": int(hit[0]["track_index"]) if hit else None,
                      "ag_life_stage": (hit[0].get("biosample_life_stage")
                                        if hit else None)})
            keep.append(a)
            tag = (f"AG head #{a['ag_track_index']} ({a['ag_life_stage']})"
                   if a["ag_head"] else "NO AG head")
            print(f"  {a['experiment']}  {a['file']}  "
                  f"{str(a['term_name'])[:26]:<26s} {str(a['curie']):>16s}  "
                  f"{a['age']:>9s}  [{tag}]")
        out[organ] = keep

    d = Path("revision/results/task0"); d.mkdir(parents=True, exist_ok=True)
    (d / "adult_negative_candidates.json").write_text(json.dumps(out, indent=2))

    print(f"\n{'='*100}\nCOVERAGE — adult DNase with {ASSEMBLY} peaks\n{'='*100}")
    for organ, rows in out.items():
        print(f"  {organ:>16s}: {len(rows)}")
    print(f"\nwrote {d}/adult_negative_candidates.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
