"""Amplitude-modulated waveform generator (vendored, numerics untouched).

    y(t) = A * (1 + m*sin(2*pi*f_mod*t + phi_mod)) * sin(2*pi*f_carrier*t + phi_carrier) + b

with f_mod < f_carrier (slow envelope over a fast carrier) and modulation depth m in
[0.5, 0.9].  Upstream: the `Synthetic_complicated_sample_AM` generator script.

Units: `t` is a normalised time axis in [0, 1] of shape (n,).  `generate_am` returns
(signal (n,), params dict with wavelengths as FRACTIONS of the window).
"""

import numpy as np

SEED     = 42

N_INSTANCES_PER_NOISE = 200
LEN_MIN, LEN_MAX      = 128, 512

AMP_TARGET     = 50.0       # base amplitude
BASELINE_RANGE = (-40, 40)

# Carrier (fast) and modulator (slow) wavelength ranges
CARRIER_WAVELENGTH_RANGE = (0.05, 0.15)  # 2-3 cycles within signal
MOD_WAVELENGTH_RANGE     = (0.3, 0.8)    # 1-3 envelope cycles
MOD_DEPTH_RANGE          = (0.5, 0.9)

NOISE_TO_DIR = {
    "clean":                       "clean",
    "smooth":                      "smooth",
    "noisy":                       "noisy",
    "positive spike":              "p_spike",
    "negative spike":              "n_spike",
    "positive-and-negative spike": "pn_spike",
    "step":                        "step",
}


# ================== AM generator ==================
def generate_am(t, rng):
    amp                = rng.uniform(0.9, 1.1) * AMP_TARGET
    carrier_wavelength = rng.uniform(*CARRIER_WAVELENGTH_RANGE)
    carrier_phase      = rng.uniform(0, 2 * np.pi)
    mod_wavelength     = rng.uniform(*MOD_WAVELENGTH_RANGE)
    mod_phase          = rng.uniform(0, 2 * np.pi)
    mod_depth          = rng.uniform(*MOD_DEPTH_RANGE)
    baseline           = rng.uniform(*BASELINE_RANGE)

    envelope = 1 + mod_depth * np.sin(2 * np.pi * t / mod_wavelength + mod_phase)
    carrier  = np.sin(2 * np.pi * t / carrier_wavelength + carrier_phase)
    signal   = amp * envelope * carrier + baseline

    return signal, {
        "carrier_wavelength": carrier_wavelength,
        "mod_wavelength":     mod_wavelength,
        "mod_depth":          mod_depth,
    }


# ================== Fluctuations ==================
def apply_fluctuation(signal, noise_class, rng):
    n   = len(signal)
    out = signal.copy()

    if noise_class == "clean":
        return out
    if noise_class == "smooth":
        out += rng.normal(0, 0.8, n)
        return out
    if noise_class == "noisy":
        out += rng.normal(0, 8.0, n)
        return out

    base_sigma = 1.5
    out += rng.normal(0, base_sigma, n)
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
        low  = max(10, int(0.04 * n))
        high = n - low
        step_positions = sorted(rng.choice(range(low, high), size=count, replace=False))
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


