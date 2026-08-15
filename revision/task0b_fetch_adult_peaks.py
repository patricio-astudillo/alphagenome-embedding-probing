#!/usr/bin/env python
"""Fetch the five ADULT non-cardiac DNase narrowPeak files.

Fills the empty cell of the 2x2 (Task 1e): the published negative panel is
entirely fetal (59-113 d) while every positive is adult heart (40-66 y), so tissue
and developmental stage are perfectly confounded.

Pinned accessions, chosen by task0_find_adult_negatives.py using the pipeline's own
file-selection rule (lib.encode_api.find_default_narrowpeak):

  SAME-CURIE stage pairs (identical ontology term as the fetal sample; only the
  life stage differs -- the cleanest possible contrast):
    brain   UBERON:0000955  ENCSR049SVH (53 y)   <- fetal ENCSR420RWU (105 d)
    kidney  UBERON:0002113  ENCSR604VIY (47 y)   <- fetal ENCSR066WZJ (80 d)
    lung    UBERON:0002048  ENCSR945JJB (47 y)   <- fetal ENCSR006IJP (112 d)

  SUBSTITUTIONS (no adult sample exists at the fetal term; closest adult match):
    liver   UBERON:0001114  ENCSR824IRT (41 y) "right lobe of liver"
                                                <- fetal "liver" UBERON:0002107
    skm     UBERON:0008450  ENCSR000ELO (27 y) "psoas muscle" (trunk musculature)
                                                <- fetal "muscle of trunk"
                                                   UBERON:0001774

The strict 3-organ panel (brain/kidney/lung) uses only the same-CURIE pairs and
substitutes nothing; the 5-organ panel matches the published panel's breadth. Both
are built, and both are reported.

NOTE the falsifiable prediction this sets up. AG's kidney head (#262) is ADULT and
was scored against a FETAL kidney label -- the Task 1 mechanism. ENCSR604VIY is
adult kidney at the exact same CURIE as head #262. With an adult kidney label that
head must snap back to normal (self-identify near the top; score BELOW 0.5 against
a cardiac-positive label). If it does not, the Task 1 explanation is wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

ENCODE = "https://www.encodeproject.org"
DATA_ROOT = Path("/mnt/local_data/data/deepmind/ag_emb_cardiac")
RAW = DATA_ROOT / "peaks_adult" / "raw"

ADULT_PANEL = {
    # name              experiment     file           curie             stage-pair?
    "brain_adult":  dict(exp="ENCSR049SVH", file="ENCFF844CAH",
                         curie="UBERON:0000955", term="brain",
                         age="53 year", same_curie=True, strict3=True),
    "kidney_adult": dict(exp="ENCSR604VIY", file="ENCFF309RNY",
                         curie="UBERON:0002113", term="kidney",
                         age="47 year", same_curie=True, strict3=True),
    "lung_adult":   dict(exp="ENCSR945JJB", file="ENCFF136IYG",
                         curie="UBERON:0002048", term="lung",
                         age="47 year", same_curie=True, strict3=True),
    "liver_adult":  dict(exp="ENCSR824IRT", file="ENCFF887PJT",
                         curie="UBERON:0001114", term="right lobe of liver",
                         age="41 year", same_curie=False, strict3=False),
    "skeletal_muscle_adult": dict(exp="ENCSR000ELO", file="ENCFF606KOP",
                                  curie="UBERON:0008450", term="psoas muscle",
                                  age="27 year", same_curie=False, strict3=False),
}


def download(name: str, meta: dict) -> Path:
    dest = RAW / f"{name}_{meta['file']}.bed.gz"
    if dest.exists():
        print(f"  {name:>24s}: already have {dest.name}")
        return dest
    url = f"{ENCODE}/files/{meta['file']}/@@download/{meta['file']}.bed.gz"
    print(f"  {name:>24s}: {url}")
    r = requests.get(url, stream=True, timeout=300)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        for chunk in r.iter_content(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    print(f"  {'':>24s}  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def main():
    print("Fetching ADULT non-cardiac DNase peaks (genome-wide narrowPeak)\n")
    manifest = {}
    for name, meta in ADULT_PANEL.items():
        p = download(name, meta)
        manifest[name] = {**meta, "path": str(p)}

    # sanity: the peaks must cover the autosomes
    import gzip
    for name, m in manifest.items():
        chroms = set()
        with gzip.open(m["path"], "rt") as fh:
            for i, line in enumerate(fh):
                if i > 200_000:
                    break
                chroms.add(line.split("\t", 1)[0])
        auto = sorted({c for c in chroms if c.startswith("chr")
                       and c[3:].isdigit()}, key=lambda c: int(c[3:]))
        print(f"  {name:>24s}: {len(auto)} autosomes present in first 200k lines")

    out = DATA_ROOT / "peaks_adult" / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {out}")
    print("\nPanels:")
    print("  strict3 (same-CURIE, no substitutions): "
          + ", ".join(n for n, m in ADULT_PANEL.items() if m["strict3"]))
    print("  five    (matches published breadth)   : "
          + ", ".join(ADULT_PANEL))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
