"""Concise AD conditions with explicit, two-sided intervals for continuous attributes.

Intervals describe the event parameter, not pointwise sample limits. Signals,
candidate boundaries and targets are generated independently of these words.
"""
from common import AD_INTERVAL_POLICY, AD_TEMPORAL_INTERVAL_POLICY


RULES = (
    "The following time series follows a recurring periodic pattern with ordinary background noise.\n"
    "The series contains segments that deviate from the usual signal.\n"
    "Time intervals and numerical ranges include both endpoints."
)
CENTRE = "The centre line follows the midpoint of the usual pattern's noise-free peak and trough."
ENVELOPES = (
    "The upper and lower envelopes follow the usual pattern's peaks and troughs; "
    "the centre line is halfway between them. These references exclude noise and follow any gradual drift."
)
RANGE = "The usual range is the usual pattern's peak-to-trough difference within one cycle, excluding noise and gradual drift."
BOUNDING_BOUNDARY_RULE = (
    "For the matching clipping episode, return the interval from its first clipped sample to its last clipped sample, "
    "including any unclipped samples between them. Do not extend the interval to times when clipping had no effect."
)


def selection_condition(row):
    """Same canonical band for both levels; absolute bounds round to the input grid.

    Keep reference_fraction as the physical event's nominal parameter. The band
    is separate metadata so changing wording cannot silently change the signal.
    """
    family = row["requirement"]
    if family in AD_TEMPORAL_INTERVAL_POLICY["requirements"]:
        event = row["private"]["events_raw"][row["target_idx"]]
        attribute = "period" if family == "frequency" else "D"
        target, reference = event[attribute], row["P"]
        policy = AD_TEMPORAL_INTERVAL_POLICY
        width = policy["relative_half_width_of_target"]
        absolute = [round(target * factor, policy["absolute_bound_decimals"]) for factor in (1 - width, 1 + width)]
        canonical = [value / reference for value in absolute]
        percentages = [round(value * 100, policy["reference_percent_decimals"]) for value in canonical]
        return {
            "policy": policy["version"], "operator": "closed_interval", "kind": "temporal",
            "attribute": "repetition_interval" if family == "frequency" else "duration",
            "reference_statistic": policy["reference_statistic"], "reference_value": reference,
            "nominal_value": target, "nominal_reference_magnitude": target / reference,
            "absolute_bounds": absolute, "canonical_reference_bounds": canonical,
            "reference_percent_bounds": percentages,
            "reference_bounds": [value / 100 for value in percentages],
            "relative_half_width_of_target": width,
        }
    if family not in AD_INTERVAL_POLICY["requirements"]:
        return None
    ev = row["candidates"][row["target_idx"]]
    frac = row["fractions"][row["condition"]]
    reference = row["private"]["swing_displayed"]
    direction = None
    if family == "shift":
        direction = "upward" if ev["sign"] > 0 else "downward"
    elif family in ("flat", "bounding"):
        reference /= 2
        sign = ev["sign"] if family == "flat" else (1 if ev["side"] == "upper" else -1) * (1 if ev["bound"] > 0 else -1)
        direction = "above" if sign > 0 else "below"
    half_width = AD_INTERVAL_POLICY["half_width_in_reference_units"]
    relative = [round(abs(frac) - half_width, 10), round(abs(frac) + half_width, 10)]
    assert relative[0] > 0, (row["id"], "band reaches the centre/no-change reference")
    condition = {
        "policy": AD_INTERVAL_POLICY["version"], "operator": "closed_interval",
        "attribute": {"shift": "amount", "amplitude": "peak_to_trough_range", "flat": "level_offset", "bounding": "bound_offset"}[family],
        "direction": direction, "side": ev.get("side"),
        "reference_statistic": AD_INTERVAL_POLICY["reference_units"][family],
        "reference_value": reference, "nominal_reference_magnitude": abs(frac),
        "reference_bounds": relative,
        "absolute_bounds": [round(v * reference, AD_INTERVAL_POLICY["absolute_bound_decimals"]) for v in relative],
    }
    if family in ("flat", "bounding"):
        # AD's original centre is a linear drift plus the sampled midpoint
        # offset. Use its unrounded value, not the rounded candidate offset or
        # the four-decimal review line. Input values retain these original units.
        p = row["private"]
        base, event = p["base"], p["events_raw"][row["target_idx"]]
        reference_step = event["s"] if family == "flat" else event["reference_step"]
        centre_raw = base["slope"] * (reference_step - (base["L"] - 1) / 2) / base["L"] + p["centre_offset_raw"]
        centre = centre_raw
        fixed_level = centre + event["sign"] * event["level"] if family == "flat" else event["absolute_bound"]
        condition.update(explicit_attribute="fixed_level" if family == "flat" else "absolute_bound", centre_at_first_step=centre,
                         reference_step=reference_step,
                         fixed_level_nominal=fixed_level,
                         explicit_level_bounds=[round(fixed_level + side * half_width * reference,
                                                      AD_INTERVAL_POLICY["absolute_bound_decimals"]) for side in (-1, 1)])
    return condition


def quantity(row, band):
    if band.get("kind") == "temporal":
        if row["level"] == 1:
            lo, hi = band["absolute_bounds"]
            return f"between {lo:g} and {hi:g} steps"
        lo, hi = band["reference_percent_bounds"]
        return f"between {lo:g}% and {hi:g}% of the usual repetition interval"
    if row["level"] == 1:
        lo, hi = band.get("explicit_level_bounds", band["absolute_bounds"])
        return f"between {lo:.2f} and {hi:.2f} units"
    lo, hi = [100 * v for v in band["reference_bounds"]]
    reference = "the usual range" if band["reference_statistic"] == "usual_range" else (
        "the way from the centre line to the " + ("upper" if band["direction"] == "above" else "lower") + " envelope"
    )
    return f"between {lo:g}% and {hi:g}% of {reference}"


def context_for_ad(row, *, temporal_criterion):
    """The caller supplies the legacy exact temporal criterion, avoiding imports of generators."""
    family = row["requirement"]
    ev = row["candidates"][row["target_idx"]]
    level = row["level"]
    band = selection_condition(row)
    definitions = []
    if band is not None and band.get("kind") == "temporal":
        amount = quantity(row, band)
        if family == "frequency":
            criterion = f"a segment where the pattern's repetition interval was {amount}"
            clause = " Its shape, amplitude and level were unchanged, and its phase was not reset at either end."
        else:
            direction = "upward" if ev["sign"] > 0 else "downward"
            # State the duration explicitly; "shifted upward for between X and Y steps" was read as a shift amount.
            criterion = f"{'an' if direction == 'upward' else 'a'} {direction} level shift lasting {amount}"
            clause = " Its shape and timing were unchanged."
        if level == 2:
            definitions.append("The usual repetition interval is the number of steps after which the usual pattern repeats.")
    elif band is not None:
        amount = quantity(row, band)
        if family == "shift":
            criterion = f"a segment where the whole pattern shifted {band['direction']}; the shift was {amount}"
            clause = " Its shape and timing were unchanged."
            definitions.append("The shift describes the underlying pattern, excluding background noise.")
            if level == 2:
                definitions.append(RANGE)
        elif family == "amplitude":
            criterion = f"a segment whose peak-to-trough range was {amount}"
            if level == 1:
                clause = " Its shape and timing were unchanged."
            else:
                anchor = "centre line" if ev["anchor"] == "centre" else "lower envelope"
                clause = f" Its {anchor}, shape and timing were unchanged; its usual amplitude resumed afterwards."
            definitions.append("Peak-to-trough range is measured within one cycle, excluding noise and gradual drift.")
            if level == 2 and ev["anchor"] != "centre":
                definitions.append("The lower envelope follows the usual pattern's troughs.")
            if level == 2:
                definitions.append("The usual range is the peak-to-trough range of the usual pattern.")
        elif family == "flat":
            if level == 1:
                criterion = f"a segment where the underlying signal was held at a constant level {amount}"
            else:
                criterion = ("a segment where the signal was held at a constant level instead of following its usual pattern; "
                             f"at the first step, that level was {amount}")
                definitions.append(ENVELOPES)
            clause = " Noise continued as usual."
        else:
            word, beyond = ("cap", "above") if ev["side"] == "upper" else ("floor", "below")
            position = amount if level == 1 else amount + ", measured at the episode's first clipped sample"
            criterion = f"a clipping episode with a constant {word} {position}"
            clause = (f" The {word} stayed at that fixed value throughout the episode. "
                      f"Readings {beyond} the {word} were recorded as the {word}; other readings were unaffected.")
            if level == 2:
                definitions.append(ENVELOPES)
            definitions.append(BOUNDING_BOUNDARY_RULE)
    elif family == "frequency":
        criterion = temporal_criterion
        clause = " Its shape, amplitude and level were unchanged, and it was not reset at either end."
        if level == 2:
            definitions.append("The usual interval is the number of steps after which the usual pattern repeats.")
    elif family == "duration":
        criterion = temporal_criterion
        clause = " Its shape and timing were unchanged."
        if level == 2:
            definitions.append("The usual interval is the number of steps after which the usual pattern repeats.")
    else:
        raise ValueError(family)
    lines = [RULES, "Report only the deviation that matches this description: " + criterion + "." + clause,
             "Every other deviation is part of normal operation and must NOT be reported.", *definitions]
    return "\n".join(lines)
