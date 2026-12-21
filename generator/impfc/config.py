"""Task quotas and signal parameters."""

VERSION = {"imp": "cit-bench-2027-imp-t3-v1", "fc": "cit-bench-2027-fc-t3-v1"}
QUOTAS = {
    "imp": {
        "shift": 24,
        "amplitude": 28,
        "flat": 24,
        "bounding": 24,
        "frequency": 34,
        "self_repetition": 33,
        "delay": 33,
    },
    "fc": {
        "shift": 20,
        "amplitude": 20,
        "flat": 20,
        "bounding": 20,
        "trend_rate": 20,
        "frequency": 34,
        "self_repetition": 33,
        "delay": 33,
    },
}
TEMPORAL = ("frequency", "self_repetition", "delay")
BASES = ("sine", "harmonic", "trend_sine", "rectified_sine", "exp_rise_decay", "pulse_train", "asym_bimodal")
SMOOTH = {"sine", "harmonic", "trend_sine"}
GAPS = (24, 32, 48)
IMP_L = (128, 256)
HISTORY = (128, 160)
HORIZONS = (24, 32, 48)
MAX_ATTEMPTS = 4000
MIN_EFFECT_SIGMA = 2.0  # mean |change - usual| over the interval, in noise sigmas
DELAY_EFFECT = 0.15  # delay scenes: mean |new delay - usual delay| over the interval, in Y's observed range
SYSTEM = {
    "imp": "You are a useful time series imputation assistant.",
    "fc": "You are a useful time series forecasting assistant.",
}


def axis_of(family):
    return "temporal" if family in TEMPORAL else "magnitude"
