"""BED file utilities: chromosome restriction, interval loading, vectorized
overlap testing.

BED format conventions:
  - 0-based half-open: an entry "chr1 1000 2000" covers genomic 1-based
    positions 1001..2000 inclusive.
  - We always sort by start when loading.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np


def restrict_bed_to_chrom(bed_path: Path, chrom: str, out_path: Path) -> int:
    """Write only lines on `chrom` to out_path. Returns count of kept rows.
    Handles both .bed and .bed.gz inputs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_keep = 0
    open_fn = gzip.open if str(bed_path).endswith(".gz") else open
    with open_fn(bed_path, "rt") as fh, out_path.open("w") as out:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if parts[0] != chrom:
                continue
            out.write(line)
            n_keep += 1
    return n_keep


def load_intervals(bed_path: Path) -> np.ndarray:
    """Load BED into a sorted (n, 2) array of (start, end), 0-based half-open."""
    if not bed_path.exists():
        return np.empty((0, 2), dtype=np.int64)
    rows = []
    with bed_path.open() as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                rows.append((int(parts[1]), int(parts[2])))
            except ValueError:
                continue
    if not rows:
        return np.empty((0, 2), dtype=np.int64)
    arr = np.array(rows, dtype=np.int64)
    arr = arr[np.argsort(arr[:, 0])]
    return arr


def overlaps_any_fast(
    bin_start_1based: np.ndarray,
    bin_end_1based: np.ndarray,
    intervals_0bhalfopen: np.ndarray,
) -> np.ndarray:
    """Vectorized bin-vs-intervals overlap test using cumulative-max-end.

    For each bin [bs, be] (1-based inclusive) and a sorted (n, 2) array of
    intervals (0-based half-open), returns a bool array indicating whether
    each bin overlaps any interval.

    Rule: bin [bs, be] overlaps interval [s, e) iff bs <= e AND be > s.
    Equivalently iff bs <= e AND be >= s + 1.

    Implementation:
      1. searchsorted(starts, bin_end + 1, 'right') gives, for each bin,
         the count of intervals with start <= bin_end. Call that `right_idx`.
      2. Among intervals[0:right_idx], we want any with end >= bin_start.
         Use a precomputed cumulative-max of end (since intervals are
         sorted by start, this answers in O(1) per bin).
    O((n_bins + n_intervals) log n_intervals) total.
    """
    if len(intervals_0bhalfopen) == 0:
        return np.zeros(len(bin_start_1based), dtype=bool)
    starts = intervals_0bhalfopen[:, 0]
    ends = intervals_0bhalfopen[:, 1]

    cum_max_end = np.maximum.accumulate(ends)
    right_idx = np.searchsorted(starts, bin_end_1based + 1, side="right")
    has_candidates = right_idx > 0
    out = np.zeros(len(bin_start_1based), dtype=bool)
    valid_idx = np.where(has_candidates)[0]
    cme = cum_max_end[right_idx[valid_idx] - 1]
    out[valid_idx] = cme >= bin_start_1based[valid_idx]
    return out
