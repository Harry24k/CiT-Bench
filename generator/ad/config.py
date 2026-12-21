"""AD layout, sampling seeds and attribute intervals."""

import hashlib
import json

SEED = 20260922
AD_L_MIN, AD_L_MAX = 160, 256
DISCORD_MIN = 1.3
MIN_CYCLES = 12
BASES = ("sine", "harmonic", "trend_sine", "rectified_sine", "exp_rise_decay", "pulse_train", "asym_bimodal")
BASE_SHAPE = {
    "sine": "smooth",
    "harmonic": "smooth",
    "rectified_sine": "smooth",
    "trend_sine": "drift",
    "exp_rise_decay": "pulse",
    "pulse_train": "pulse",
    "asym_bimodal": "pulse",
}
AD_TEMPORAL_INTERVAL_POLICY = {
    "version": "target-relative-temporal-15pct-v1",
    "requirements": ["frequency", "duration"],
    "relative_half_width_of_target": 0.15,
    "reference_statistic": "usual_repetition_interval",
    "absolute_bound_decimals": 2,
    "reference_percent_decimals": 2,
    "endpoints": "inclusive",
    "semantics": "selection_property_not_endpoint_tolerance",
    "rounding": "nearest; validate both displayed bands independently",
}
BOUNDING_POLICY = {
    "version": "fixed-absolute-partial-clipping-v2",
    "threshold": "constant_absolute_value_over_episode",
    "relative_reference_time": "first_actually_clipped_sample",
    "application_window": "random_start_and_duration_1_to_2.5_usual_periods",
    "answer_span": "first_to_last_actually_clipped_sample_in_matching_episode_inclusive",
    "include_unclipped_interior": True,
    "min_clipped_samples": 4,
    "min_unclipped_inside_answer": 3,
    "endpoint_min_consecutive_clipped": 2,
    "endpoint_min_effect": "max(0.02, noise_sigma)",
    "min_between_application_windows_periods": 1,
    "max_attempts": 6000,
}
AD_INTERVAL_POLICY = {
    "version": "reference-width-intervals-absolute-levels-v3",
    "requirements": ["shift", "amplitude", "flat", "bounding"],
    "half_width_in_reference_units": 0.10,
    "reference_units": {
        "shift": "usual_range",
        "amplitude": "usual_range",
        "flat": "centre_to_envelope",
        "bounding": "centre_to_envelope",
    },
    "absolute_bound_decimals": 2,
    "endpoints": "inclusive",
    "semantics": "event_parameter_not_individual_noisy_samples",
    "temporal_parameters": "see_temporal_conditions",
    "flat_level1": "absolute_fixed_level_interval_no_centre_reference",
    "flat_level2": "relative_offset_at_first_step",
    "amplitude_level1": "absolute_peak_to_trough_interval_no_scaling_anchor_clause",
    "bounding_level1": "absolute_constant_cap_or_floor_interval",
    "bounding_level2": "relative_offset_at_first_clipped_sample_held_constant",
}

QUOTAS = {"shift": 12, "amplitude": 14, "flat": 12, "bounding": 12, "frequency": 25, "duration": 25}
AXIS = {f: "temporal" if f in ("frequency", "duration") else "magnitude" for f in QUOTAS}


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
