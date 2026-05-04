"""Helper module for loading the held-out biosample manifest.

Used by phase_e_01/02/03 to consume holdout_biosamples.yaml.

Manifest is searched (in order) at:
  1. Path passed via load_manifest(path=...)
  2. ./holdout_biosamples.yaml (current working dir)
  3. <holdout_manifest.py's parent>/holdout_biosamples.yaml
  4. <holdout_manifest.py's grandparent>/holdout_biosamples.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional


def _candidate_paths(explicit: Optional[Path] = None) -> list[Path]:
    """Return list of candidate manifest paths to try, in order."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    # CWD
    candidates.append(Path.cwd() / "holdout_biosamples.yaml")
    # alongside this module
    here = Path(__file__).resolve().parent
    candidates.append(here / "holdout_biosamples.yaml")
    # one level up (common for scripts in subdirs)
    candidates.append(here.parent / "holdout_biosamples.yaml")
    return candidates


def load_manifest(path: Optional[Path] = None) -> list[dict]:
    """Load and return the list of biosample dicts from the manifest YAML.

    Searches sensible locations if `path` is None.
    """
    tried = []
    found = None
    for candidate in _candidate_paths(path):
        tried.append(str(candidate))
        if candidate.exists():
            found = candidate
            break

    if found is None:
        raise FileNotFoundError(
            f"Holdout biosample manifest not found. Tried:\n  "
            + "\n  ".join(tried)
            + "\nCreate one (see template) or pass --manifest <path>."
        )

    # Use PyYAML if available; otherwise fall back to a tiny inline parser
    # for our simple manifest format. We prefer PyYAML for robustness.
    try:
        import yaml
    except ImportError:
        raise ImportError(
            "PyYAML is required to read the holdout biosample manifest. "
            "Install with: pip install pyyaml"
        )

    data = yaml.safe_load(found.read_text())
    if not isinstance(data, dict) or "holdout_biosamples" not in data:
        raise ValueError(
            f"Manifest {found} must have a top-level 'holdout_biosamples' key."
        )
    biosamples = data["holdout_biosamples"]
    if not isinstance(biosamples, list) or not biosamples:
        raise ValueError(f"Manifest {found} 'holdout_biosamples' must be a non-empty list.")

    # Validate required fields
    required = {"name", "accession", "curie", "biosample_term_name", "biosample_type"}
    for entry in biosamples:
        missing = required - set(entry.keys())
        if missing:
            raise ValueError(
                f"Biosample entry {entry.get('name', '?')} missing fields: {missing}"
            )

    return biosamples


def resolve_biosample(name: str, manifest_path: Optional[Path] = None) -> dict:
    """Look up a biosample by name in the manifest. Raises if not found."""
    biosamples = load_manifest(manifest_path)
    for entry in biosamples:
        if entry["name"] == name:
            return entry
    available = [e["name"] for e in biosamples]
    raise ValueError(
        f"Biosample '{name}' not found in manifest. Available: {available}"
    )


def iter_biosamples(name: Optional[str] = None,
                     manifest_path: Optional[Path] = None) -> list[dict]:
    """Return [single biosample] if name given, else all biosamples in manifest."""
    if name:
        return [resolve_biosample(name, manifest_path)]
    return load_manifest(manifest_path)