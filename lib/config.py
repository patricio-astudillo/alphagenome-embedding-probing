"""Config loading with simple `extends` inheritance.

A chromosome-specific config can declare `extends: _base.yaml` and only
override the keys that differ. The loader does a deep merge with the
child overriding the parent.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`. Lists in
    `override` replace lists in `base` outright (not concatenated)."""
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config, resolving `extends:` if present.

    `extends` is interpreted relative to the config file's directory.
    Loading is non-recursive (we only chase one level of extends) — that's
    enough for our base + per-chrom pattern.
    """
    p = Path(path).resolve()
    cfg = yaml.safe_load(p.read_text())
    if "extends" in cfg:
        base_rel = cfg.pop("extends")
        base_path = (p.parent / base_rel).resolve()
        if not base_path.exists():
            raise FileNotFoundError(f"extends target missing: {base_path}")
        base = yaml.safe_load(base_path.read_text())
        cfg = _deep_merge(base, cfg)
    return cfg
