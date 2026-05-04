#!/usr/bin/env python
"""Phase E step 0 (v3): find ENCODE DNase biosamples NOT in AG catalog,
across multiple organ systems.

Generalization of v2 from cardiac-only to arbitrary organ-slim queries.
The goal is to identify 2-3 held-out biosamples across distinct organ
systems for the multi-biosample E.2 generalization test.

By default queries five organ systems: heart, brain, liver, kidney, lung.
For each, finds DNase-seq experiments and reports which biosample CURIEs
are absent from AG's 305-track DNase catalog.

Output:
  - Rich table per organ with held-out candidates
  - CSV: held_out_candidates.csv (one row per candidate, sorted by score)
  - JSON: held_out_summary.json (structured summary for programmatic use)

Picking criteria (in order of preference):
  1. CURIE absent from AG's DNase catalog (mandatory)
  2. ≥2 biological replicates (more reliable peak calls)
  3. Released after 2018 (ENCODE 4 reprocessed, GRCh38 narrowPeak available)
  4. Primary tissue or primary cell preferred over in-vitro differentiated
  5. Clear single-tissue annotation (avoid pooled or aggregate experiments)

Usage:
  python phase_e_00_find_holdout_biosamples_v3.py \\
      --ag-catalog /mnt/local_data/data/ag_emb_cardiac/track_metadata/track_metadata_dnase.json \\
      --organs heart brain liver kidney lung \\
      [--limit 50]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from rich import print
from rich.table import Table


ENCODE_BASE = "https://www.encodeproject.org"
PATH_RE = re.compile(r"^/biosample-types/(?P<bt>[^_]+)_(?P<onto>[^_]+)_(?P<id>[^/]+)/?$")


def parse_biosample_path(path: str) -> tuple[str, str]:
    """Parse a biosample_ontology path string into (biosample_type, curie)."""
    if not isinstance(path, str) or not path:
        return ("", "")
    bare = path.strip("/").split("/", 1)
    if len(bare) < 2 or bare[0] != "biosample-types":
        return ("", "")
    body = bare[1]
    m = re.search(r"_(?P<onto>[A-Z]+)_(?P<id>\d+)$", body)
    if not m:
        return ("", "")
    biosample_type_raw = body[:m.start()].replace("_", " ")
    curie = f"{m.group('onto')}:{m.group('id')}"
    return (biosample_type_raw, curie)


def encode_search(params: dict, limit: int = 100) -> list[dict]:
    p = dict(params)
    p.setdefault("type", "Experiment")
    p.setdefault("status", "released")
    p.setdefault("format", "json")
    p.setdefault("limit", limit)
    url = f"{ENCODE_BASE}/search/?{urlencode(p, doseq=True)}"
    req = Request(url, headers={"Accept": "application/json"})
    with urlopen(req, timeout=120) as r:
        data = json.loads(r.read())
    return data.get("@graph", [])


def get_experiment(accession: str) -> dict:
    url = f"{ENCODE_BASE}/experiments/{accession}/?format=json"
    req = Request(url, headers={"Accept": "application/json"})
    with urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def organ_specific_term_queries(organ: str) -> list[dict]:
    """Per-organ supplementary term-name queries to catch experiments
    that may not be tagged with the right organ_slim. Most of these are
    derived from common cell-type subtypes within each organ."""
    extra = {
        "heart": ["cardiac muscle cell", "cardiac fibroblast",
                  "cardiac myoblast"],
        "brain": ["astrocyte", "neuron", "neural progenitor cell",
                  "oligodendrocyte"],
        "liver": ["hepatocyte"],
        "kidney": ["epithelial cell of nephron",
                    "kidney epithelial cell"],
        "lung": ["epithelial cell of alveolus of lung",
                  "fibroblast of lung"],
        "muscle": ["skeletal muscle cell", "myoblast", "myocyte"],
        "skeletal_muscle": ["skeletal muscle cell", "myoblast"],
        "intestine": ["epithelial cell of small intestine"],
        "stomach": ["epithelial cell of stomach"],
        "pancreas": ["pancreatic acinar cell"],
        "adipose tissue": ["adipocyte", "preadipocyte"],
    }
    queries = []
    for term in extra.get(organ.lower(), []):
        queries.append({"assay_title": "DNase-seq",
                         "biosample_ontology.term_name": term})
    return queries


def query_organ(organ: str, limit: int) -> set:
    """Run all queries for a given organ, return set of unique experiment
    accessions."""
    queries = [
        {"assay_title": "DNase-seq",
         "biosample_ontology.organ_slims": organ,
         "replicates.library.biosample.donor.organism.scientific_name":
             "Homo sapiens"},
    ] + organ_specific_term_queries(organ)

    seen = set()
    for q in queries:
        try:
            results = encode_search(q, limit=limit)
        except Exception as e:
            print(f"[yellow]  query {q} failed: {e}[/yellow]")
            continue
        for exp in results:
            seen.add(exp["accession"])
    return seen


def fetch_experiment_records(accessions: set, ag_curies: set) -> list[dict]:
    """For each accession, fetch full record and extract metadata."""
    rows = []
    n = len(accessions)
    for i, acc in enumerate(sorted(accessions), start=1):
        if i % 10 == 0:
            print(f"[dim]    fetched {i}/{n}...[/dim]")
        try:
            exp = get_experiment(acc)
        except Exception as e:
            print(f"[yellow]    failed to fetch {acc}: {e}[/yellow]")
            continue

        ont_field = exp.get("biosample_ontology", "")
        if isinstance(ont_field, dict):
            curie = ont_field.get("term_id", "")
            term = ont_field.get("term_name", "")
            btype = ont_field.get("classification", "")
        else:
            btype, curie = parse_biosample_path(ont_field)
            term = exp.get("biosample_summary", "")
            if term.startswith("Homo sapiens "):
                term = term[len("Homo sapiens "):]
            if "(" in term:
                term = term.split("(")[0].strip()
            if not term:
                term = exp.get("biosample_term_name", "")

        date_released = exp.get("date_released", "") or exp.get("date_submitted", "")
        n_reps = len(exp.get("replicates", []))
        in_ag = curie in ag_curies if curie else False

        rows.append({
            "accession": acc,
            "curie": curie,
            "term_name": term[:60],
            "biosample_type": btype,
            "n_replicates": n_reps,
            "date_released": date_released[:10] if date_released else "",
            "in_ag": in_ag,
        })
    return rows


def score_candidate(row: dict) -> float:
    """Composite score for held-out candidate ranking. Higher = better."""
    score = 0.0
    score += min(row["n_replicates"], 4) * 2.0  # up to +8 for 4+ replicates
    if row["date_released"]:
        try:
            year = int(row["date_released"][:4])
            if year >= 2020:
                score += 4
            elif year >= 2018:
                score += 2
            elif year >= 2015:
                score += 1
        except (ValueError, IndexError):
            pass
    bt = row["biosample_type"].lower()
    if "tissue" in bt:
        score += 3
    elif "primary cell" in bt:
        score += 2
    elif "in vitro differentiated" in bt:
        score += 1
    return score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ag-catalog", required=True)
    ap.add_argument("--organs", nargs="+",
                    default=["heart", "brain", "liver", "kidney", "lung"])
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out-csv", default=None,
                    help="Path to write held-out candidates CSV (default: alongside catalog)")
    ap.add_argument("--out-json", default=None,
                    help="Path to write JSON summary")
    args = ap.parse_args()

    catalog_path = Path(args.ag_catalog)
    if not catalog_path.exists():
        print(f"[red]AG catalog not found: {catalog_path}[/red]")
        return 2
    catalog = json.loads(catalog_path.read_text())
    ag_curies = {(e.get("ontology_curie") or "").strip()
                  for e in catalog if e.get("ontology_curie")}
    print(f"[dim]AG DNase catalog: {len(ag_curies)} unique CURIEs[/dim]\n")

    # --- Per-organ queries and aggregation ---
    organ_rows = {}  # organ -> list of rows
    seen_globally = set()  # avoid double-fetching across organ queries

    for organ in args.organs:
        print(f"[bold]Querying ENCODE for DNase-seq in '{organ}'...[/bold]")
        accessions = query_organ(organ, args.limit)
        new_acc = accessions - seen_globally
        seen_globally.update(accessions)
        print(f"[dim]  {len(accessions)} experiments returned, "
              f"{len(new_acc)} new, fetching full records...[/dim]")
        rows = fetch_experiment_records(new_acc, ag_curies)
        organ_rows[organ] = rows
        n_held = sum(1 for r in rows if not r["in_ag"] and r["curie"])
        n_in_ag = sum(1 for r in rows if r["in_ag"])
        print(f"[dim]  {organ}: {n_in_ag} in-AG, {n_held} held-out\n[/dim]")

    # --- Render per-organ tables ---
    all_held_out = []
    for organ, rows in organ_rows.items():
        held_out = [r for r in rows if not r["in_ag"] and r["curie"]]
        for r in held_out:
            r["organ"] = organ
            r["score"] = score_candidate(r)
        held_out.sort(key=lambda r: -r["score"])
        all_held_out.extend(held_out)

        if not held_out:
            continue
        print(f"[bold green]Held-out candidates: {organ} ({len(held_out)})[/bold green]")
        tbl = Table()
        for c in ["accession", "term_name", "curie", "biosample_type",
                   "n_replicates", "date_released", "score"]:
            tbl.add_column(c)
        for r in held_out[:15]:
            tbl.add_row(r["accession"], r["term_name"], r["curie"],
                        r["biosample_type"], str(r["n_replicates"]),
                        r["date_released"], f"{r['score']:.1f}")
        if len(held_out) > 15:
            tbl.add_row("...", f"and {len(held_out) - 15} more",
                        "", "", "", "", "")
        print(tbl)
        print()

    # --- Top picks across organs (one per organ) ---
    print(f"[bold]Top recommended pick per organ:[/bold]")
    top_picks = {}
    for organ, rows in organ_rows.items():
        held_out = [r for r in rows if not r["in_ag"] and r["curie"]]
        if not held_out:
            continue
        held_out.sort(key=lambda r: -score_candidate(r))
        top_picks[organ] = held_out[0]

    if top_picks:
        tbl = Table(title="Top picks for multi-biosample Phase E")
        for c in ["organ", "accession", "term_name", "curie",
                   "biosample_type", "n_replicates", "date_released",
                   "score"]:
            tbl.add_column(c)
        for organ, r in top_picks.items():
            tbl.add_row(organ, r["accession"], r["term_name"], r["curie"],
                        r["biosample_type"], str(r["n_replicates"]),
                        r["date_released"], f"{score_candidate(r):.1f}")
        print(tbl)

    # --- Output files ---
    out_csv_path = (Path(args.out_csv) if args.out_csv
                     else catalog_path.parent / "held_out_candidates.csv")
    if all_held_out:
        with out_csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["organ", "accession", "term_name", "curie",
                              "biosample_type", "n_replicates",
                              "date_released", "score"])
            for r in sorted(all_held_out, key=lambda r: (r["organ"], -r["score"])):
                writer.writerow([
                    r["organ"], r["accession"], r["term_name"],
                    r["curie"], r["biosample_type"], r["n_replicates"],
                    r["date_released"], f"{r['score']:.1f}"
                ])
        print(f"\n[green]Wrote {out_csv_path}[/green]")

    out_json_path = (Path(args.out_json) if args.out_json
                      else catalog_path.parent / "held_out_summary.json")
    summary = {
        "ag_catalog_size": len(ag_curies),
        "organs_queried": list(args.organs),
        "n_held_out_total": len(all_held_out),
        "n_held_out_per_organ": {organ: sum(1 for r in rows
                                              if not r["in_ag"] and r["curie"])
                                    for organ, rows in organ_rows.items()},
        "top_picks": {organ: {"accession": r["accession"],
                                "term_name": r["term_name"],
                                "curie": r["curie"],
                                "biosample_type": r["biosample_type"],
                                "n_replicates": r["n_replicates"],
                                "date_released": r["date_released"],
                                "score": score_candidate(r)}
                       for organ, r in top_picks.items()},
        "all_held_out": [{**{k: v for k, v in r.items() if k != "in_ag"}}
                          for r in sorted(all_held_out,
                                            key=lambda r: (r["organ"],
                                                           -r["score"]))],
    }
    out_json_path.write_text(json.dumps(summary, indent=2))
    print(f"[green]Wrote {out_json_path}[/green]")

    print(f"\n[bold]Next step:[/bold]")
    print(f"[dim]Review the top picks above. Pick 2-3 biosamples from "
          f"distinct organ systems and add them to a holdout_biosamples "
          f"manifest, then re-run phase_e_01/02/03 per biosample.[/dim]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())