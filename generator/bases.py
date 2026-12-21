"""Waveforms and observation models shared by AD, IMP and FC."""

import numpy as np


def _rectified_sine(u, p):
    return np.abs(np.sin(np.pi * u))


def _exp_rise_decay(u, p):
    r, tau = p["rise"], p["tau"]
    rising = u / r
    decay = np.exp(-(u - r) / tau)
    return np.where(u < r, rising, decay)


def _asym_gauss(u, u0, sl, sr, h):
    d = u - u0
    d = d - np.round(d)  # wrap across cycle boundaries
    s = np.where(d < 0, sl, sr)
    return h * np.exp(-0.5 * (d / s) ** 2)


def _pulse_train(u, p):
    return _asym_gauss(u, p["u0"], p["sig_l"], p["sig_r"], 1.0)


def _asym_bimodal(u, p):
    return _asym_gauss(u, p["u1"], p["s1"], p["s1"], 1.0) + _asym_gauss(u, p["u2"], p["s2"], p["s2"], p["h2"])


WAVE_FN = {
    "exp_rise_decay": _exp_rise_decay,
    "pulse_train": _pulse_train,
    "asym_bimodal": _asym_bimodal,
    "rectified_sine": _rectified_sine,
}


def sample_shape_params(family, rng):
    if family == "exp_rise_decay":
        return {"rise": float(rng.uniform(0.05, 0.12)), "tau": float(rng.uniform(0.15, 0.30))}
    if family == "pulse_train":
        sig_l = float(rng.uniform(1 / 28, 1 / 21))  # sig_r = 1.7*sig_l <= P/12
        return {"u0": float(rng.uniform(0.25, 0.45)), "sig_l": sig_l, "sig_r": 1.7 * sig_l}
    if family == "asym_bimodal":
        return {
            "u1": float(rng.uniform(0.18, 0.26)),
            "s1": float(rng.uniform(0.04, 0.06)),
            "u2": float(rng.uniform(0.55, 0.65)),
            "s2": float(rng.uniform(0.08, 0.11)),
            "h2": float(rng.uniform(0.45, 0.70)),
        }
    return {}


PERIODIC_SHAPE = {"sine", "trend_sine"}


def sample_shape(family, rng):
    if family in PERIODIC_SHAPE:
        return {}
    if family == "harmonic":
        n = int(rng.choice([2, 3]))
        return {
            "amps": [1.0] + [float(rng.uniform(0.25, 0.6) / k) for k in range(2, n + 1)],
            "phis": [float(rng.uniform(0, 2 * np.pi)) for _ in range(n)],
        }
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) else float(v))
        for k, v in sample_shape_params(family, rng).items()
    }


def template(family, u, shape):
    u = np.mod(np.asarray(u, dtype=float), 1.0)
    if family in PERIODIC_SHAPE:
        return np.sin(2 * np.pi * u)
    if family == "harmonic":
        return sum(
            a * np.sin(2 * np.pi * k * u + ph)
            for k, (a, ph) in enumerate(zip(shape["amps"], shape["phis"]), 1)
        )
    return WAVE_FN[family](
        u, {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in shape.items()}
    ).astype(float)


def normalizer(family, shape):
    g = np.linspace(0, 1, 4000, endpoint=False)
    v = template(family, g, shape)
    return float((v.min() + v.max()) / 2), float(np.ptp(v))


def unit_shape(family, u, shape, norm):
    """Template rescaled to [-0.5, 0.5]: the usual signal is centre + swing * unit_shape."""
    mid, ptp = norm
    return (template(family, u, shape) - mid) / ptp


def phase_track(L, P, phase0, rate_mult=None, jitter=0.0, rng=None):
    """u[t]: phase in cycles. The step INTO t advances the phase by rate_mult[t] / P, so the samples of a
    frequency event (rate_mult != 1 on [s, e]) are exactly the steps s..e stated in the prompt and labelled
    in AD; with jitter every new cycle draws its own length P (1 + U(-j, j))."""
    u = np.empty(L)
    u[0] = phase0
    mult = np.ones(L) if rate_mult is None else np.asarray(rate_mult, dtype=float)
    cycle = P * (1 + rng.uniform(-jitter, jitter)) if jitter else float(P)
    for t in range(1, L):
        u[t] = u[t - 1] + mult[t] / cycle
        if jitter and np.floor(u[t]) != np.floor(u[t - 1]):
            cycle = P * (1 + rng.uniform(-jitter, jitter))
    return u


def sampled_extremes(base):
    """Lowest and highest unit-shape value at the phases one cycle is actually sampled at (phase0 + t / P)."""
    norm = normalizer(base["family"], base["shape"])
    u = base["phase0"] + np.arange(base["P"]) / base["P"]
    v = unit_shape(base["family"], u, base["shape"], norm)
    return float(v.min()), float(v.max())


def observed_stats(base, scale):
    """(range, centre offset) of the sampled usual signal: scale x (max - min) and scale x (max + min) / 2.
    The usual range, the envelopes and the centre line stated in the prompts are these observable values,
    not the extremes of the continuous shape between samples."""
    lo, hi = sampled_extremes(base)
    return scale * (hi - lo), scale * (hi + lo) / 2


def sample_imp_base(family, P, L, rng):
    """Raw-unit parameters in the style of generate_citb_imp (range R = 10^U(1,2), offset U(-50,150))."""
    shape = sample_shape(family, rng)
    R = float(10 ** rng.uniform(1, 2))
    b0 = float(rng.uniform(-50, 150))
    phase0 = float(rng.uniform(0, 1))
    slope = (
        float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.0) * R / (L - 1)) if family == "trend_sine" else 0.0
    )
    return {
        "family": family,
        "P": int(P),
        "shape": shape,
        "R": R,
        "b0": b0,
        "phase0": phase0,
        "slope": slope,
        "L": int(L),
    }


def render_imp(base, rate_mult=None):
    """Usual signal in raw units for a phase track. Returns (signal, centre line); swing = R."""
    L = base["L"]
    t = np.arange(L)
    u = phase_track(L, base["P"], base["phase0"], rate_mult)
    norm = normalizer(base["family"], base["shape"])
    centre = base["b0"] + base["slope"] * (t - (L - 1) / 2)
    return centre + base["R"] * unit_shape(base["family"], u, base["shape"], norm), centre


def sample_ad_base(family, P, L, rng):
    shape = sample_shape(family, rng)
    jitter = 0.0  # final v1: fixed sampling phases (like IMP); the stated range / envelopes are then exactly the sampled extremes
    slope = (
        float(rng.choice([-1, 1]) * rng.uniform(0.6, 1.2))
        if family == "trend_sine"
        else float(rng.uniform(-0.3, 0.3))
    )
    return {
        "family": family,
        "P": int(P),
        "shape": shape,
        "phase0": float(rng.uniform(0, 1)),
        "jitter": jitter,
        "slope": slope,
        "noise_sigma": float(rng.uniform(0.02, 0.15)),
        "L": int(L),
    }


def render_ad(base, rate_mult=None, jitter_seed=None):
    """Unit-variance zero-mean periodic part + linear trend, in pre-standardization units.
    Returns (signal, centre line, swing). The jitter draws come from `jitter_seed` so that the usual
    track and the event track share cycle lengths."""
    L = base["L"]
    t = np.arange(L)
    rng = np.random.default_rng(jitter_seed)
    u = phase_track(L, base["P"], base["phase0"], rate_mult, base["jitter"], rng)
    norm = normalizer(base["family"], base["shape"])
    us = unit_shape(base["family"], u, base["shape"], norm)  # in [-0.5, 0.5]
    g = np.linspace(0, 1, 4000, endpoint=False)
    ref = unit_shape(base["family"], g, base["shape"], norm)
    scale = 1.0 / float(ref.std())  # unit variance over a full cycle
    trend = base["slope"] * (t - (L - 1) / 2) / L
    return scale * us + trend, trend, scale  # centre line = trend (midpoint of the envelope is 0)
