"""Number <-> time-series-word codec.

A series x is mapped to one scale exponent k and one value in [-1, 1] per observation:

    k = smallest integer with 10**k >= max|x|   (k >= -2; an all-zero series gives k = 0)
    z = x / 10**k

Each z is located on a grid of 201 points g_i = (2i - 200) / 200 by its lower neighbour
`lo` and the offset `frac` towards the next point, so that z = (1 - frac) g_lo + frac g_lo+1
exactly.  Text numbers are written in the original units with max(0, 4 - k) decimals.
"""
from __future__ import annotations

import math

import numpy as np

N_GRID = 201            # grid points; value rows 0..200 of the embedding table
MISSING_ROW = 201       # table row of a missing observation
TABLE_ROWS = 202
MIN_K = -2
KAPPA = 3.0             # temperature of the scale word: e(k) = b + tanh(k / KAPPA) d
DECIMAL_BUDGET = 4
SEP = ", "

# per-position codes of `ts_lo` (see neots.prompt.render)
NOT_TS = -3
SCALE = -2
MISSING = -1


def scale_k(*series) -> int:
    """Scale exponent shared by all the given series (NaN ignored)."""
    v = np.concatenate([np.asarray(s, dtype=np.float64).ravel() for s in series])
    v = v[np.isfinite(v)]
    if v.size == 0 or float(np.max(np.abs(v))) == 0.0:
        return 0
    m = float(np.max(np.abs(v)))
    k = int(math.floor(math.log10(m)))
    while 10.0 ** k < m:            # compare the doubles; a rounded log can be off by one
        k += 1
    while 10.0 ** (k - 1) >= m:
        k -= 1
    return max(MIN_K, k)


def quantize(x, k: int) -> tuple[np.ndarray, np.ndarray]:
    """x (N,) in original units -> (lo (N,) int64, frac (N,) float32).
    lo is the lower grid neighbour in 0..199, or MISSING for NaN."""
    z = np.asarray(x, dtype=np.float64).ravel() / (10.0 ** k)
    miss = ~np.isfinite(z)
    u = (np.where(miss, -1.0, z) + 1.0) * ((N_GRID - 1) / 2.0)
    lo = np.clip(np.floor(u), 0, N_GRID - 2).astype(np.int64)
    frac = np.clip(u - lo, 0.0, 1.0).astype(np.float32)   # |z| > 1 saturates at the ends
    lo[miss] = MISSING
    frac[miss] = 0.0
    return lo, frac


def decimals(k: int) -> int:
    return max(0, DECIMAL_BUDGET - int(k))


def fmt_value(v: float, k: int) -> str:
    """One value as text at scale 10**k; trailing zeros removed, NaN for a missing value."""
    if not math.isfinite(v):
        return "NaN"
    d = decimals(k)
    r = round(float(v), d)
    if r == 0:
        r = 0.0
    s = f"{r:.{d}f}" if d else str(int(round(r)))
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def fmt_series(x, k: int, sep: str = SEP) -> str:
    return sep.join(fmt_value(float(v), k) for v in np.asarray(x, dtype=np.float64).ravel())
