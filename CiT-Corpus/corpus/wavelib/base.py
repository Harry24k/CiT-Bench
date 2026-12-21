"""Trend / periodic / fluctuation generators (vendored, numerics untouched).

Upstream: the `SUSHI_var_128_512` generator script.  Only the pure generator functions are
kept here -- `TREND_GENERATORS`, `PERIODIC_GENERATORS`, `apply_fluctuation` and the shape
constants they read.

Treat the bodies as fixed: a change here changes every waveform series.

Units: `t` is a normalised time axis in [0, 1] of shape (n,); the returned signal is in the
family's own amplitude convention (AMP_TARGET ~ 50-100, baseline in BASELINE_RANGE).
"""

import numpy as np

SEED = 42
N_INSTANCES_PER_CLASS = 100
LEN_MIN, LEN_MAX = 128, 512  # inclusive range

NOISE_TO_DIR = {
    "clean": "clean",
    "smooth": "smooth",
    "noisy": "noisy",
    "positive spike": "p_spike",
    "negative spike": "n_spike",
    "positive-and-negative spike": "pn_spike",
}

# Pair groups: members share length at same (noise, instance_idx)
PAIR_GROUPS = [
    ("constant",),                       # singleton
    ("linear increase", "linear decrease"),
    ("exponential growth", "exponential decay"),
    ("inverted exponential growth", "inverted exponential decay"),
    ("sigmoid", "inverted sigmoid"),
    ("gaussian", "inverted gaussian"),
    ("concave", "convex"),
    ("cubic function", "negative cubic function"),
    ("sinusoidal wave",),                # singleton
    ("square wave",),                    # singleton
    ("sawtooth wave", "reverse sawtooth wave"),
    ("triangle wave",),                  # singleton
]

PATTERN_TO_DIR_ID = {
    "constant": "00", "linear increase": "01", "linear decrease": "02",
    "concave": "03", "convex": "04", "exponential growth": "05",
    "inverted exponential growth": "06", "exponential decay": "07",
    "inverted exponential decay": "08", "sigmoid": "09",
    "inverted sigmoid": "10", "cubic function": "11",
    "negative cubic function": "12", "gaussian": "13", "inverted gaussian": "14",
    "sinusoidal wave": "20", "square wave": "21", "sawtooth wave": "22",
    "reverse sawtooth wave": "23", "triangle wave": "24",
}

AMP_TARGET = 100.0
BASELINE_RANGE = (-40, 40)


# ================== Trend generators (t ∈ [0, 1]) ==================
def trend_constant(t, rng):
    return np.full_like(t, rng.uniform(*BASELINE_RANGE))


def trend_linear_increase(t, rng):
    amp = rng.uniform(0.8, 1.2) * AMP_TARGET
    b = rng.uniform(*BASELINE_RANGE) - amp / 2
    return amp * t + b


def trend_linear_decrease(t, rng):
    amp = rng.uniform(0.8, 1.2) * AMP_TARGET
    b = rng.uniform(*BASELINE_RANGE) + amp / 2
    return -amp * t + b


def trend_concave(t, rng):
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    s = t - 0.5
    baseline = rng.uniform(*BASELINE_RANGE)
    return -4 * amp * (s ** 2) + amp + baseline


def trend_convex(t, rng):
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    s = t - 0.5
    baseline = rng.uniform(*BASELINE_RANGE)
    return 4 * amp * (s ** 2) + baseline


def trend_exp_growth(t, rng):
    b = rng.uniform(3.0, 4.5)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    a = amp / (np.exp(b) - 1)
    c = rng.uniform(*BASELINE_RANGE) - a
    return a * np.exp(b * t) + c


def trend_inv_exp_growth(t, rng):
    b = rng.uniform(3.0, 4.5)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    a = -amp / (np.exp(b) - 1)
    c = rng.uniform(*BASELINE_RANGE) - a
    return a * np.exp(b * t) + c


def trend_exp_decay(t, rng):
    b = rng.uniform(-4.5, -3.0)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    a = amp / (1 - np.exp(b))
    c = rng.uniform(*BASELINE_RANGE) - a * np.exp(b)
    return a * np.exp(b * t) + c


def trend_inv_exp_decay(t, rng):
    b = rng.uniform(-4.5, -3.0)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    a = -amp / (1 - np.exp(b))
    c = rng.uniform(*BASELINE_RANGE) - a * np.exp(b)
    return a * np.exp(b * t) + c


def trend_sigmoid(t, rng):
    b = rng.uniform(8, 14)
    c = rng.uniform(0.35, 0.65)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    d = rng.uniform(*BASELINE_RANGE) - amp / 2
    return amp / (1 + np.exp(-b * (t - c))) + d


def trend_inv_sigmoid(t, rng):
    b = rng.uniform(8, 14)
    c = rng.uniform(0.35, 0.65)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    d = rng.uniform(*BASELINE_RANGE) + amp / 2
    return -amp / (1 + np.exp(-b * (t - c))) + d


def trend_cubic(t, rng):
    s = t - 0.5
    f = 4 * s ** 3 - s
    f_range = f.max() - f.min()
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    baseline = rng.uniform(*BASELINE_RANGE)
    return amp * f / f_range + baseline


def trend_neg_cubic(t, rng):
    s = t - 0.5
    f = -(4 * s ** 3 - s)
    f_range = f.max() - f.min()
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    baseline = rng.uniform(*BASELINE_RANGE)
    return amp * f / f_range + baseline


def trend_gaussian(t, rng):
    b = rng.uniform(0.35, 0.65)
    c = rng.uniform(0.12, 0.22)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    d = rng.uniform(*BASELINE_RANGE)
    return amp * np.exp(-((t - b) / c) ** 2) + d


def trend_inv_gaussian(t, rng):
    b = rng.uniform(0.35, 0.65)
    c = rng.uniform(0.12, 0.22)
    amp = rng.uniform(0.9, 1.1) * AMP_TARGET
    d = rng.uniform(*BASELINE_RANGE) + amp
    return -amp * np.exp(-((t - b) / c) ** 2) + d


# ================== Periodic generators ==================
def periodic_sinusoidal(t, rng):
    amp = rng.uniform(0.45, 0.55) * AMP_TARGET
    wavelength = rng.uniform(0.15, 0.45)
    phase = rng.uniform(0, 2 * np.pi)
    baseline = rng.uniform(*BASELINE_RANGE)
    return amp * np.sin(2 * np.pi * t / wavelength + phase) + baseline


def periodic_square(t, rng):
    amp = rng.uniform(0.45, 0.55) * AMP_TARGET
    wavelength = rng.uniform(0.15, 0.45)
    phase = rng.uniform(0, 2 * np.pi)
    baseline = rng.uniform(*BASELINE_RANGE)
    return amp * np.sign(np.sin(2 * np.pi * t / wavelength + phase)) + baseline


def _sawtooth(x):
    return 2 * (x - np.floor(x + 0.5))


def periodic_sawtooth(t, rng):
    amp = rng.uniform(0.45, 0.55) * AMP_TARGET
    wavelength = rng.uniform(0.15, 0.45)
    phase = rng.uniform(0, 1.0)
    baseline = rng.uniform(*BASELINE_RANGE)
    return amp * _sawtooth(t / wavelength + phase) + baseline


def periodic_reverse_sawtooth(t, rng):
    amp = rng.uniform(0.45, 0.55) * AMP_TARGET
    wavelength = rng.uniform(0.15, 0.45)
    phase = rng.uniform(0, 1.0)
    baseline = rng.uniform(*BASELINE_RANGE)
    return -amp * _sawtooth(t / wavelength + phase) + baseline


def _triangle(x):
    return 2 * np.abs(2 * (x - np.floor(x + 0.5))) - 1


def periodic_triangle(t, rng):
    amp = rng.uniform(0.45, 0.55) * AMP_TARGET
    wavelength = rng.uniform(0.15, 0.45)
    phase = rng.uniform(0, 1.0)
    baseline = rng.uniform(*BASELINE_RANGE)
    return amp * _triangle(t / wavelength + phase) + baseline


TREND_GENERATORS = {
    "constant": trend_constant,
    "linear increase": trend_linear_increase,
    "linear decrease": trend_linear_decrease,
    "concave": trend_concave,
    "convex": trend_convex,
    "exponential growth": trend_exp_growth,
    "inverted exponential growth": trend_inv_exp_growth,
    "exponential decay": trend_exp_decay,
    "inverted exponential decay": trend_inv_exp_decay,
    "sigmoid": trend_sigmoid,
    "inverted sigmoid": trend_inv_sigmoid,
    "cubic function": trend_cubic,
    "negative cubic function": trend_neg_cubic,
    "gaussian": trend_gaussian,
    "inverted gaussian": trend_inv_gaussian,
    "sinusoidal wave": periodic_sinusoidal,
    "square wave": periodic_square,
    "sawtooth wave": periodic_sawtooth,
    "reverse sawtooth wave": periodic_reverse_sawtooth,
    "triangle wave": periodic_triangle,
}


# ================== Fluctuations ==================
def apply_fluctuation(signal, noise_class, rng):
    n = len(signal)
    out = signal.copy()

    if noise_class == "clean":
        return out
    if noise_class == "smooth":
        out += rng.normal(0, 0.8, n)
        return out
    if noise_class == "noisy":
        out += rng.normal(0, 8.0, n)
        return out

    # Spike/step: base σ
    base_sigma = 1.5
    out += rng.normal(0, base_sigma, n)

    # Scale spike count by length relative to 512 baseline (~4-8 spikes)
    scale = n / 512.0

    if noise_class == "positive spike":
        count = max(2, int(round(rng.integers(4, 9) * scale)))
        positions = rng.choice(n, size=count, replace=False)
        for p in positions:
            out[p] += rng.uniform(20, 35)

    elif noise_class == "negative spike":
        count = max(2, int(round(rng.integers(4, 9) * scale)))
        positions = rng.choice(n, size=count, replace=False)
        for p in positions:
            out[p] -= rng.uniform(20, 35)

    elif noise_class == "positive-and-negative spike":
        pos_count = max(2, int(round(rng.integers(3, 7) * scale)))
        neg_count = max(2, int(round(rng.integers(3, 7) * scale)))
        pos_positions = rng.choice(n, size=pos_count, replace=False)
        neg_positions = rng.choice(n, size=neg_count, replace=False)
        for p in pos_positions:
            out[p] += rng.uniform(20, 35)
        for p in neg_positions:
            out[p] -= rng.uniform(20, 35)

    elif noise_class == "step":
        count = max(3, int(round(rng.integers(5, 11) * scale)))
        low = max(10, int(0.04 * n))
        high = n - low
        step_positions = sorted(rng.choice(range(low, high), size=count, replace=False))

        # Cap cumulative drift to 30% of base signal amplitude
        base_amplitude = float(signal.max() - signal.min())
        max_drift = 0.3 * base_amplitude if base_amplitude > 0 else 30.0
        cumulative = 0.0

        for p in step_positions:
            magnitude = rng.uniform(10, 25)
            if cumulative > max_drift:
                sign = -1
            elif cumulative < -max_drift:
                sign = 1
            else:
                sign = rng.choice([-1, 1])
            out[p:] += sign * magnitude
            cumulative += sign * magnitude

    return out


