"""File formats and the frozen paired benchmark protocol."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "cit-bench-2027-paired-v15.1"
PROTOCOL_VERSION = "cit-bench-2027-direct2048-imp-penalty1-ad5-restored-direct-v17.1"
PROMPT_REVISION_FILE = "provenance/duration_lasting_revision.json"
IMP_BOUND_DECIMALS = 2
IMP_FLAT_DECIMALS = 2
IMP_AMPLITUDE_DECIMALS = 2
AD_TEMPORAL_INTERVAL_POLICY = {
    "version": "target-relative-temporal-15pct-v1",
    "requirements": ["frequency", "duration"],
    "relative_half_width_of_target": 0.15,
    "reference_statistic": "usual_repetition_interval",
    "absolute_bound_decimals": 2, "reference_percent_decimals": 2,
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
    "min_clipped_samples": 4, "min_unclipped_inside_answer": 3,
    "endpoint_min_consecutive_clipped": 2,
    "endpoint_min_effect": "max(0.02, noise_sigma)",
    "min_between_application_windows_periods": 1,
    "max_attempts": 6000,
}
AD_INTERVAL_POLICY = {
    "version": "reference-width-intervals-absolute-levels-v3",
    "requirements": ["shift", "amplitude", "flat", "bounding"],
    "half_width_in_reference_units": 0.10,
    "reference_units": {"shift": "usual_range", "amplitude": "usual_range",
                        "flat": "centre_to_envelope", "bounding": "centre_to_envelope"},
    "absolute_bound_decimals": 2,
    "endpoints": "inclusive",
    "semantics": "event_parameter_not_individual_noisy_samples",
    "temporal_parameters": "see_temporal_conditions",
    "imputation_parameters": "point_parameters_absolute_levels_and_numeric_scaling_baseline",
    "flat_level1": "absolute_fixed_level_interval_no_centre_reference",
    "flat_level2": "relative_offset_at_first_step",
    "amplitude_level1": "absolute_peak_to_trough_interval_no_scaling_anchor_clause",
    "bounding_level1": "absolute_constant_cap_or_floor_interval",
    "bounding_level2": "relative_offset_at_first_clipped_sample_held_constant",
}
QUOTAS = {
    "ad": {"shift": 12, "amplitude": 14, "flat": 12, "bounding": 12, "frequency": 25, "duration": 25},
    "imp": {"shift": 12, "amplitude": 14, "flat": 12, "bounding": 12, "frequency": 50},
}
AXIS = {f: "temporal" if f in ("frequency", "duration") else "magnitude" for f in QUOTAS["ad"]}
PROTOCOL = {
    "version": PROTOCOL_VERSION, "dataset_version": VERSION, "prompt_style": "direct", "max_tokens": 2048,
    "temperature": 1.0, "top_p": 1.0, "top_k": -1,
    "chat_template_kwargs": {"enable_thinking": False},
    "input_values": {"ad": "original_generated_before_whole_series_standardization",
                     "imp": "original_generated_unchanged", "per_series_standardization": False},
    "ad": {"rounds": [1, 1, 1, 1, 1], "need_valid": 1, "selection": "first_valid_span", "iou_threshold": 0.5,
           "valid_response": "integer_interval_in_series_bounds", "null_response": "invalid_retry", "exhausted": "incorrect",
           "continuous_conditions": AD_INTERVAL_POLICY, "temporal_conditions": AD_TEMPORAL_INTERVAL_POLICY,
           "bounding": BOUNDING_POLICY},
    "imp": {"rounds": [25, 5, 5, 5], "need_valid": 25, "selection": "first_25_valid",
            "absolute_bound_decimals": IMP_BOUND_DECIMALS,
            "absolute_flat_decimals": IMP_FLAT_DECIMALS,
            "amplitude_baseline_decimals": IMP_AMPLITUDE_DECIMALS,
            "incomplete": "fixed_penalty", "failure_score": 1.0, "missing_response": "fixed_penalty",
            "aggregation": "all_queries_including_failures"},
    "retry_trigger": "fewer_than_required_valid_samples_only",
    "null_queries": False,
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def observations(row):
    if row["task"] == "ad":
        return row["series"]
    return {k: row["input"][k] for k in ("values", "gap", "decimals")}


def truth(row):
    return row["answer"] if row["task"] == "ad" else row["private"]["truth"]
