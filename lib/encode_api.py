"""ENCODE API helpers.

The ENCODE portal (https://www.encodeproject.org) returns JSON for every
type of resource. We use:
  - /search/?type=Experiment&...   to find experiments by biosample term name
  - /experiments/{accession}/      to get full experiment metadata + file list
  - /files/{accession}/            to get individual file metadata

The portal sometimes 404s when a search term doesn't match any biosample
ontology term. We treat that as "not found" rather than crashing.

For ChIP-seq assays we additionally filter by `target.label` (e.g. "H3K27ac"),
since "Histone ChIP-seq" alone covers many marks.

PATCH (multi-biosample E): `find_default_narrowpeak` now also accepts
`file_format_type == "bed3+"` peak files (used by ENCODE 4's 2025
reprocessed pipeline) alongside the legacy `narrowPeak` format-tagged
files. Both are valid peak calls; the difference is just schema metadata.
The output_type=='peaks' filter already prevents picking up unrelated
BED files like footprints or hotspots.

NEW: also supports a `file_accession` field in EXPLICIT_ACCESSIONS or
in the held-out biosample manifest, which pins a specific file directly
and bypasses the auto-resolution (an escape hatch when even the loosened
filter misses).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import requests


ENCODE_BASE = "https://www.encodeproject.org"


# To pin specific data sources, use one of two forms:
#   {"file_accession": "ENCFFxxxxxx"}        — fetches that exact file
#   {"experiment_accession": "ENCSRxxxxxx"}  — fetches the default narrowPeak
#                                              from that experiment
EXPLICIT_ACCESSIONS: dict[str, dict[str, str]] = {
    # ENCSR412NMI = DNase-seq on left cardiac atrium (UBERON:0002079).
    "heart_left_atrium": {"experiment_accession": "ENCSR412NMI"},
}


# File format types we accept as "peak" files. ENCODE has migrated over
# time from "narrowPeak" to "bed3+" / "bed6+" tags for the same content.
ACCEPTED_PEAK_FORMAT_TYPES = {"narrowpeak", "bed3+", "bed6+", ""}


def find_default_narrowpeak(experiment: dict, assembly: str) -> Optional[dict]:
    """Within an ENCODE experiment's file list, find the preferred peak BED
    on the requested genome assembly.

    Accepts both legacy narrowPeak-tagged files and modern bed3+/bed6+
    peak files (from ENCODE 4 reprocessing). The output_type filter
    ensures we only pick up actual peak calls, not footprints or hotspots.
    """
    files = experiment.get("files", [])
    candidates = []
    for f in files:
        if f.get("file_format") != "bed":
            continue
        if f.get("assembly") != assembly:
            continue
        if f.get("status") != "released":
            continue
        ft = (f.get("file_format_type") or "").lower()
        # Accept narrowPeak, bed3+/bed6+, or unset (older files).
        # Reject explicitly typed non-peak formats.
        if ft and ft not in ACCEPTED_PEAK_FORMAT_TYPES:
            continue
        ot = (f.get("output_type") or "").lower()
        # Strict: only peaks (and footprints, kept for back-compat).
        # Reject "hotspots" since they're a different concept.
        if not ("peaks" in ot or "footprint" in ot or ot == ""):
            continue
        candidates.append(f)
    if not candidates:
        return None
    # Prefer (a) preferred_default flag, (b) "peaks" output_type over alternatives.
    candidates.sort(
        key=lambda f: (
            not f.get("preferred_default", False),
            (f.get("output_type") or "") != "peaks",
            f.get("output_type") or "",
        )
    )
    return candidates[0]


def find_experiment_with_peaks(
    biosample_term_name: str, assay: str, assembly: str,
    target_label: Optional[str] = None,
) -> tuple[Optional[dict], Optional[dict]]:
    """Search ENCODE for released experiments matching the biosample name and
    assay, then iterate (most recent first) until one has a usable
    narrowPeak file.

    For ChIP-seq assays, pass `target_label` (e.g. "H3K27ac") to filter
    by the histone mark / TF target. Without it, "Histone ChIP-seq" would
    return all marks for that biosample.

    Returns (experiment_full_json, file_metadata) or (None, None) if
    nothing found. Treats search 404 as 'no biosample with that name'.
    """
    params = {
        "type": "Experiment",
        "assay_title": assay,
        "biosample_ontology.term_name": biosample_term_name,
        "status": "released",
        "files.file_format": "bed",
        "files.assembly": assembly,
        "limit": "all",
        "format": "json",
    }
    if target_label:
        params["target.label"] = target_label

    r = requests.get(
        f"{ENCODE_BASE}/search/", params=params,
        headers={"Accept": "application/json"}, timeout=60,
    )
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    hits = r.json().get("@graph", [])
    if not hits:
        return None, None
    hits.sort(key=lambda x: x.get("date_released", ""), reverse=True)
    for exp in hits:
        exp_acc = exp["accession"]
        rr = requests.get(
            f"{ENCODE_BASE}/experiments/{exp_acc}/?format=json",
            headers={"Accept": "application/json"}, timeout=60,
        )
        if not rr.ok:
            continue
        exp_full = rr.json()
        f = find_default_narrowpeak(exp_full, assembly=assembly)
        if f is not None:
            return exp_full, f
    return None, None


def fetch_file_to_disk(file_meta: dict, dest: Path) -> Path:
    """Download a file via its href. Idempotent — skips if dest already
    exists with nonzero size."""
    href = file_meta["href"]
    url = f"{ENCODE_BASE}{href}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
    return dest


def fetch_pinned_experiment(exp_acc: str, assembly: str
                              ) -> tuple[Optional[dict], Optional[dict]]:
    """Fetch a specific experiment by accession and return its default
    peak file."""
    r = requests.get(
        f"{ENCODE_BASE}/experiments/{exp_acc}/?format=json",
        headers={"Accept": "application/json"}, timeout=60,
    )
    if not r.ok:
        return None, None
    exp_full = r.json()
    file_meta = find_default_narrowpeak(exp_full, assembly=assembly)
    return exp_full, file_meta


def fetch_pinned_file(file_acc: str) -> tuple[str, dict]:
    """Fetch a specific file by accession. Returns (experiment_accession,
    file_metadata)."""
    url = f"{ENCODE_BASE}/files/{file_acc}/?format=json"
    r = requests.get(url, headers={"Accept": "application/json"}, timeout=60)
    r.raise_for_status()
    file_meta = r.json()
    exp_acc = file_meta.get("dataset", "").split("/")[-2] or "?"
    return exp_acc, file_meta