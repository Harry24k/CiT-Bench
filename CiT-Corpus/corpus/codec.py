"""Scale exponent and number format shared by the generators.

    k = smallest integer with 10**k >= max|x|   (k >= -2)
    text numbers carry max(0, 4 - k) decimals, trailing zeros removed
"""
from __future__ import annotations

import numpy as np

N_DIV = 200                    # grid subdivisions of [-1, 1] used by NeoTS
S_MIN_K = -2                   # scale floor 10**-2
DECIMAL_BUDGET = 4             # answer text keeps about 4 significant digits
STEP = 2.0 / N_DIV
HALF_BIN = 0.5 * STEP
Z_TOL = HALF_BIN + 1e-6        # legal slack of |x| / 10**k above 1


def scale_k(x) -> int:
    """Scale exponent k of a window (Scale = 10**k).  x: (L,) or a list of (L,) arrays,
    raw units, NaN allowed and ignored.  Returns int, >= S_MIN_K.

    k is the SMALLEST integer with `10.0**k >= max|x|`, decided by comparing the actual
    doubles rather than by rounding a logarithm, so `|x| / 10**k <= 1` holds exactly (a
    log-rounding rule can be off by one at powers of ten and push a point outside the
    grid).  An all-zero window returns k = 0: no information is lost, every point lands in
    the same bin anyway."""
    xs = x if isinstance(x, (list, tuple)) else [x]
    v = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in xs]) \
        if len(xs) else np.zeros(0)
    v = v[np.isfinite(v)]
    assert v.size, "scale_k: window has no finite values"
    m = float(np.max(np.abs(v)))
    if m == 0.0:
        return 0
    k = int(np.floor(np.log10(m)))
    while 10.0 ** k < m:                 # log10 rounded down at a power of ten
        k += 1
    while 10.0 ** (k - 1) >= m:          # ... or rounded up
        k -= 1
    return max(S_MIN_K, k)


def to_z(x, k: int) -> np.ndarray:
    """z = x / 10**k.  x: (L,) raw units -> (L,) float64, dimensionless.  Observed points
    satisfy |z| <= 1 (+ fp dust) when k came from `scale_k` on the same values."""
    return np.asarray(x, dtype=np.float64) / (10.0 ** k)


def scale_of(k: int) -> float:
    """Scale = 10**k as a float (raw units per z unit)."""
    return 10.0 ** k


def decimals(k: int) -> int:
    """Decimal places of the raw-number text at scale 10**k: max(0, 4 - k).  Gives ~4
    significant digits (relative precision ~1e-4 of the Scale) at every k."""
    return max(0, DECIMAL_BUDGET - int(k))


def fmt_val(v: float, k: int) -> str:
    """One raw value -> text at scale 10**k.  Non-finite -> "NaN" (a hidden input point;
    answers carry no missing values)."""
    if not np.isfinite(v):
        return "NaN"
    d = decimals(k)
    r = round(float(v), d)
    if r == 0:
        r = 0.0                                   # never emit "-0.0"
    s = f"{r:.{d}f}" if d else str(int(round(r)))
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s if s else "0"


def fmt_vals(xs, k: int, sep: str = " ") -> str:
    """(L,) raw values -> separated text at scale 10**k."""
    return sep.join(fmt_val(v, k) for v in np.asarray(xs, dtype=np.float64).ravel())
