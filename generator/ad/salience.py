"""Matrix-profile checks for candidate deviations."""

import numpy as np


def matrix_profile(x: np.ndarray, m: int) -> np.ndarray:
    n = len(x) - m + 1
    if n <= 2:
        raise ValueError("subsequence length too large")
    S = np.lib.stride_tricks.sliding_window_view(x, m)
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    Z = (S - mu) / np.maximum(sd, 1e-9)
    corr = (Z @ Z.T) / m
    d2 = np.maximum(2.0 * m * (1.0 - corr), 0.0)
    idx = np.arange(n)
    excl = max(1, m // 2)
    d2[np.abs(idx[:, None] - idx[None, :]) < excl] = np.inf
    return np.sqrt(d2.min(axis=1))


def span_score(mp: np.ndarray, s: int, e: int, m: int) -> float:
    """Largest profile value among windows that overlap [s, e]."""
    lo = max(0, s - m + 1)
    hi = min(len(mp) - 1, e)
    hi = max(hi, lo)
    return float(np.max(mp[lo : hi + 1]))


def discord_ratios(shown, P, supports):
    mp = matrix_profile(np.asarray(shown, dtype=float), P)
    free = np.ones(len(mp), dtype=bool)
    for s, e in supports:
        free[max(0, s - P + 1) : e + 1] = False
    floor = float(mp[free].max())
    return [float(span_score(mp, s, e, P) / floor) for s, e in supports]
