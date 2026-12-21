"""Seeded draws, periodic anchors, bursts and delayed waves."""

import hashlib

import numpy as np

from .. import bases
from .config import VERSION


def rng_for(task, sid, attempt):
    h = hashlib.sha256(f"{VERSION[task]}|{sid}|{attempt}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def q(x, grid):
    """Round to the display grid, never to zero."""
    v = float(np.round(x / grid) * grid)
    return v if abs(v) >= grid else float(np.sign(x) * grid or grid)


def align_centre_sample(base, rng):
    """Choose phase0 so that the sampled usual signal meets its centre line."""
    P = base["P"]

    def residual(phase):
        v = bases.template(base["family"], np.asarray(phase)[..., None] + np.arange(P) / P, base["shape"])
        return v[..., 0] - (v.min(axis=-1) + v.max(axis=-1)) / 2

    grid = np.linspace(0, 1, 513)
    r = residual(grid)
    brackets = np.flatnonzero(r[:-1] * r[1:] <= 0)
    if not len(brackets):
        return False
    k = int(rng.choice(brackets))
    lo, hi = grid[k : k + 2]
    for _ in range(60):
        mid = (lo + hi) / 2
        if float(residual(lo)) * float(residual(mid)) <= 0:
            hi = mid
        else:
            lo = mid
    base["phase0"] = float(((lo + hi) / 2 - int(rng.integers(P)) / P) % 1)
    return True


SINGLE = ("hump", "skewed", "ramp_up", "ramp_down", "plateau")
DOUBLE_P = 0.35  # share of two-peaked bursts among the bursts that are not the referenced one
DOUBLE_MIN_W = 12  # a two-peaked burst needs at least this many steps to show both peaks


def peaks(s):
    """Indices of the local maxima of a noise-free burst (a flat top counts once)."""
    out, k = [], 1
    while k < len(s) - 1:
        m = k
        while m + 1 < len(s) - 1 and abs(s[m + 1] - s[k]) < 1e-12:
            m += 1
        if s[k] > s[k - 1] + 1e-12 and s[m] > s[m + 1] + 1e-12:
            out.append((k + m) // 2)
        k = m + 1
    return out


def burst_ok(s, kind):
    """Single-peaked: rises, then falls. Two-peaked: two peaks >= 3 steps apart, the dip between them visible
    (<= 85% of the lower peak) but high (>= 40% of the burst height), so the two peaks read as one burst."""
    pk = peaks(s)
    if kind != "double":
        return len(pk) == 1
    if len(pk) != 2 or pk[1] - pk[0] < 3:
        return False
    saddle = float(s[pk[0] : pk[1] + 1].min())
    return 0.4 * s.max() <= saddle <= 0.85 * min(s[pk[0]], s[pk[1]])


def burst_shape(w, rng, kind=None):
    """A smooth burst of w steps with height 1 whose first and last steps sit exactly on the quiet level.
    A burst leaves the quiet level and returns to it; it has one peak, or two peaks with a high dip between them.
    kind: None (random: two-peaked with probability DOUBLE_P when w allows), "single" (any single-peaked kind) or "double"."""
    t = np.linspace(0, 1, w)
    taper = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.minimum(t, 1 - t) / 0.25, 0, 1))
    if kind is None:
        kind = "double" if w >= DOUBLE_MIN_W and rng.uniform() < DOUBLE_P else "single"
    for _ in range(1000):
        k = "double" if kind == "double" else SINGLE[int(rng.integers(len(SINGLE)))]
        if k == "hump":
            core = np.exp(-(((t - rng.uniform(0.35, 0.65)) / rng.uniform(0.12, 0.22)) ** 2))
        elif k == "skewed":
            a, b = rng.uniform(1.5, 4), rng.uniform(1.5, 4)
            core = t**a * (1 - t) ** b
        elif k == "ramp_up":
            core = t ** rng.uniform(1, 3)
        elif k == "ramp_down":
            core = (1 - t) ** rng.uniform(1, 3)
        elif k == "plateau":
            a, b = rng.uniform(0.15, 0.35), rng.uniform(0.65, 0.85)
            core = 1 / (1 + np.exp(-(t - a) * 30)) / (1 + np.exp((t - b) * 30))
        else:
            c1, c2 = rng.uniform(0.25, 0.38), rng.uniform(0.62, 0.75)
            level = rng.uniform(0.45, 0.65)
            shelf = 1 / (1 + np.exp(-(t - c1) * 25)) / (1 + np.exp((t - c2) * 25))
            bumps = sum(
                rng.uniform(0.7, 1.0) * np.exp(-(((t - c) / rng.uniform(0.06, 0.1)) ** 2)) for c in (c1, c2)
            )
            core = level * shelf + (1 - level) * bumps
        shape = core * taper
        shape = shape / shape.max()
        if burst_ok(shape, k):
            return shape, k
    raise RuntimeError(f"no {kind} burst of {w} steps")


def smooth_wave(n, rng):
    """Irregular smooth wave in [0, 1] without a period (Gaussian-smoothed noise)."""
    scale = rng.uniform(2.5, 4.0)
    k = np.exp(-0.5 * (np.arange(-12, 13) / scale) ** 2)
    w = np.convolve(rng.normal(size=n + 80), k / k.sum(), mode="same")[40 : 40 + n]
    return (w - w.min()) / (w.max() - w.min()), float(scale)


def curvature_ok(y, joints, limit):
    """|second difference| at and next to every joint stays within the wave's own 90th percentile."""
    return all(
        abs(y[t + 1] - 2 * y[t] + y[t - 1]) <= limit for j in joints for t in (j - 1, j) if 0 < t < len(y) - 1
    )
