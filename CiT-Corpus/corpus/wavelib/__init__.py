"""Waveform vocabulary of the waveform generators.

12 patterns: constant, linear increase/decrease, exponential growth/decay, sigmoid,
gaussian, the four periodic waves and "level shift" -- a flat baseline that steps once to a
new level at a random position (20-80%), by 0.8-1.2 x AMP_TARGET, in either direction.

`constant` x {smooth, noisy} is excluded at the draw level (`draw_pat_noise`).

The generator modules `base` / `periodic` / `am` / `damped` are vendored; their numerics
must not change.
"""
from __future__ import annotations

import numpy as np

from . import am as _AM
from . import base as _B
from . import damped as _DO
from . import periodic as _PD

LEVEL_SHIFT = "level shift"

PATTERNS = [
    "constant",
    "linear increase",
    "linear decrease",
    "exponential growth",
    "exponential decay",
    "sigmoid",
    "gaussian",
    LEVEL_SHIFT,
    "sinusoidal wave",
    "square wave",
    "sawtooth wave",
    "triangle wave",
]

PERIODIC = ("sinusoidal wave", "square wave", "sawtooth wave", "triangle wave")

def patterns() -> list[str]:
    return list(PATTERNS)


def noises() -> list[str]:
    """The 6 noise classes; `step` is excluded."""
    return [n for n in _B.NOISE_TO_DIR if n != "step"]


def am_mod():
    return _AM


def damped_mod():
    return _DO


def periodic_mod():
    return _PD


def _trend_level_shift(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    amp = rng.uniform(0.8, 1.2) * _B.AMP_TARGET
    p = rng.uniform(0.2, 0.8)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    base = rng.uniform(*_B.BASELINE_RANGE) - sign * amp / 2.0
    return np.where(t < p, base, base + sign * amp)


def _base(pattern: str, n: int, rng: np.random.Generator) -> np.ndarray:
    assert pattern in PATTERNS, f"pattern {pattern!r} not in trimmed vocabulary"
    t = np.linspace(0, 1, n)
    if pattern == LEVEL_SHIFT:
        return _trend_level_shift(t, rng)
    return _B.TREND_GENERATORS[pattern](t, rng)


def synth(pattern: str, noise: str, n: int, rng: np.random.Generator) -> np.ndarray:
    return _B.apply_fluctuation(_base(pattern, n, rng), noise, rng)


def synth_clean_and_noisy(pattern: str, noise: str, n: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    base = _base(pattern, n, rng)
    return base, _B.apply_fluctuation(base, noise, rng)


SPIKE_CLASSES = ("positive spike", "negative spike", "positive-and-negative spike")


def synth_repair(pattern: str, spike_class: str, n: int, rng: np.random.Generator,
                 sigma_lo: float = 2.5, sigma_hi: float = 8.0):
    """(input, answer, spike_positions, sigma) for the spike-repair tasks.

    The jitter is drawn ONCE and PRESERVED verbatim in the answer -- only the spike deltas
    differ between input and answer, so the answer can only be produced by reading the
    input point by point.  sigma in [2.5, 8] on AMP_TARGET=100 keeps spikes (20-35) at
    >= 2.5 sigma, so which points are spikes is never ambiguous.
    """
    assert spike_class in SPIKE_CLASSES, spike_class
    base = _base(pattern, n, rng)
    sigma = float(rng.uniform(sigma_lo, sigma_hi))
    ans = base + rng.normal(0, sigma, n)
    inp = ans.copy()
    sc = n / 512.0
    pos: list[int] = []

    def _hit(sign: int, count: int) -> None:
        # positions never overlap across calls: a +spike and a -spike landing on
        # the same index would partially cancel, leaving a delta indistinguishable
        # from jitter (breaks the >= 2.5 sigma spike-identifiability guarantee)
        pool = np.setdiff1d(np.arange(n), np.asarray(pos, int))
        idx = rng.choice(pool, size=count, replace=False)
        for p in idx:
            inp[p] += sign * rng.uniform(20, 35)
        pos.extend(int(p) for p in idx)

    if spike_class == "positive spike":
        _hit(+1, max(2, int(round(rng.integers(4, 9) * sc))))
    elif spike_class == "negative spike":
        _hit(-1, max(2, int(round(rng.integers(4, 9) * sc))))
    else:
        _hit(+1, max(2, int(round(rng.integers(3, 7) * sc))))
        _hit(-1, max(2, int(round(rng.integers(3, 7) * sc))))
    return inp, ans, sorted(pos), sigma


def draw_pat_noise(rng: np.random.Generator, pats: list[str] | None = None,
                   noise_pool: list[str] | None = None) -> tuple[str, str]:
    """(pattern, noise) draw with one exclusion: constant never takes smooth/noisy (pure
    noise on an amplitude-0 base)."""
    while True:
        pat = str(rng.choice(pats if pats is not None else PATTERNS))
        noise = str(rng.choice(noise_pool if noise_pool is not None else noises()))
        if pat == "constant" and noise in ("smooth", "noisy"):
            continue
        return pat, noise
