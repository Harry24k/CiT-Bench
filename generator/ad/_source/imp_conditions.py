"""Absolute L1 levels and amplitude scaling about a numeric baseline.

Bounding acts on noisy readings at a constant threshold. Amplitude acts on
the usual underlying signal before background noise is added. L1 supplies
the scaling baseline numerically; L2 identifies it through observed statistics.
"""
import numpy as np

from common import digest, observations, IMP_BOUND_DECIMALS, IMP_FLAT_DECIMALS, IMP_AMPLITUDE_DECIMALS


def number(value):
    """Short decimal notation for exact event factors (e.g. 0.5, 1.5)."""
    value = round(float(value), 2)
    return f"{value:.2f}".rstrip("0").rstrip(".") if value else "0"


def prepare_imp(row):
    p, family = row["private"], row["requirement"]
    ev = p["target"]
    s, e = ev["s"], ev["s"] + ev["D"]
    if family == "flat":
        raw_level = p["centre_line"][s] + ev["sign"] * ev["level"]
        ev["absolute_level"] = round(raw_level, IMP_FLAT_DECIMALS)
        ev["absolute_level_decimals"] = IMP_FLAT_DECIMALS
        gs, ge = row["input"]["gap"]
        old_truth = digest(p["truth"])
        mean = np.asarray(p["full_mean"]).copy()
        mean[s:e] = ev["absolute_level"]
        p["full_mean"] = mean.tolist()
        p["gt_mean"] = mean[gs:ge].tolist()
        p["truth"] = (mean + np.asarray(p["noise"]))[gs:ge].tolist()
        changed = digest(p["truth"]) != old_truth
        row["provenance"].update(target_revision="fixed_absolute_flat_2dp", previous_truth_sha256=old_truth,
                                 truth_changed=changed)
        if changed:
            row["provenance"].update(reused_scene=False, reused_base_and_noise=True)
    elif family == "bounding":
        raw_bound = p["centre_line"][s] + (1 if ev["side"] == "upper" else -1) * ev["bound"]
        ev["absolute_bound"] = round(raw_bound, IMP_BOUND_DECIMALS)
        ev["absolute_bound_decimals"] = IMP_BOUND_DECIMALS
        ev["reference_step"] = s
        gs, ge = row["input"]["gap"]
        old_truth = digest(p["truth"])
        values = np.asarray(p["full_mean"]) + np.asarray(p["noise"])
        clip = np.minimum if ev["side"] == "upper" else np.maximum
        values[s:e] = clip(values[s:e], ev["absolute_bound"])
        p["truth"] = values[gs:ge].tolist()
        p["gt_censor"] = [{"s": s - gs, "e": e - gs, "side": ev["side"],
                           "level": [ev["absolute_bound"]] * (e - s)}]
        changed = digest(p["truth"]) != old_truth
        row["provenance"].update(target_revision="fixed_absolute_bound_2dp", previous_truth_sha256=old_truth,
                                  truth_changed=changed)
        if changed:
            row["provenance"].update(reused_scene=False, reused_base_and_noise=True)
    elif family == "amplitude":
        from bases import render_imp

        # Align the recurring signal itself to the printed anchor. Rounding only
        # the instruction would break the unchanged centre/lower-envelope rule
        # in L2 and would add jumps at the formerly exact baseline crossings.
        old_truth, old_observations = digest(p["truth"]), digest(observations(row))
        origin = np.asarray(p["scaling_origin"])
        slope = round(float(p["base"]["slope"]), IMP_AMPLITUDE_DECIMALS)
        level = round(float(origin[s]), IMP_AMPLITUDE_DECIMALS)
        base = p["base"]
        anchor_offset = p["centre_offset"] - (p["swing"] / 2 if ev["anchor"] != "centre" else 0)
        base["slope"] = slope
        base["b0"] = level - anchor_offset - slope * (s - (base["L"] - 1) / 2)
        usual, centre = render_imp(base)
        centre += p["centre_offset"]
        origin = centre if ev["anchor"] == "centre" else centre - p["swing"] / 2
        assert np.allclose(origin, level + slope * (np.arange(len(origin)) - s), rtol=0, atol=1e-10)
        assert np.allclose(usual[[s, e]], origin[[s, e]], rtol=0, atol=1e-7 * p["swing"])
        mean = usual.copy()
        mean[s:e] = origin[s:e] + ev["factor"] * (usual[s:e] - origin[s:e])
        values = mean + np.asarray(p["noise"])
        gs, ge = row["input"]["gap"]
        row["input"]["values"] = [round(float(v), row["input"]["decimals"]) if not gs <= i < ge else None
                                    for i, v in enumerate(values)]
        p.update(usual_signal=usual.tolist(), centre_line=centre.tolist(), scaling_origin=origin.tolist(),
                 full_mean=mean.tolist(), gt_mean=mean[gs:ge].tolist(), truth=values[gs:ge].tolist(),
                 normalization=1.0 / float(np.ptp([v for v in row["input"]["values"] if v is not None])))
        ev["numeric_baseline"] = {"level_at_start": level,
                                  "level_per_step": slope, "reference_step": s}
        ev["numeric_baseline_decimals"] = IMP_AMPLITUDE_DECIMALS
        row["provenance"].update(target_revision="amplitude_base_anchor_2dp", reused_scene=False,
                                 reused_shape_phase_and_noise=True, previous_truth_sha256=old_truth,
                                 previous_observations_sha256=old_observations,
                                 truth_changed=digest(p["truth"]) != old_truth,
                                 observations_changed=digest(observations(row)) != old_observations)
    if family in ("flat", "bounding", "amplitude"):
        if row["level"] == 1:
            params = ({"absolute_level": ev["absolute_level"]} if family == "flat" else
                      {"absolute_bound": ev["absolute_bound"], "side": ev["side"]} if family == "bounding" else
                      {"factor": ev["factor"], "numeric_baseline": ev["numeric_baseline"]})
        else:
            params = {"reference_fraction": row["reference_fraction"], "reference_step": s,
                      **({"scaling_anchor": ev["anchor"]} if family == "amplitude" else {})}
        row["instruction"] = {"kind": family, "s": s, "e": e, **params}


def context_for_imp(row):
    import text
    import build_v2 as extension
    p, family, level = row["private"], row["requirement"], row["level"]
    ev, d, frac = p["target"], row["input"]["decimals"], row["reference_fraction"]
    s, last = ev["s"], ev["s"] + ev["D"] - 1
    head = f"From step {s} through step {last}, "
    if family == "flat" and level == 1:
        return head + f"the underlying signal was held at the constant value {ev['absolute_level']:.{IMP_FLAT_DECIMALS}f} instead of following its usual pattern. Noise continued as usual."
    if family == "bounding":
        upper = ev["side"] == "upper"
        word, beyond = ("cap", "above") if upper else ("floor", "below")
        if level == 1:
            position = f"at {ev['absolute_bound']:.{IMP_BOUND_DECIMALS}f} units"
            definition = ""
        else:
            position = text._frac(text.LEVEL_FRAC, frac if upper else -frac) + f" as of step {s}"
            definition = " " + text.IMP_DEFINITION[text.IMP_FAMILY_DEF[family]]
        return (head + f"a constant {word} was in effect. The {word} was {position} and stayed at that fixed value throughout the interval. "
                f"Readings {beyond} it were recorded as the {word}; other readings were unaffected." + definition)
    if family == "amplitude" and level == 1:
        baseline = ev["numeric_baseline"]
        factor = number(ev["factor"])
        value = f"{baseline['level_at_start']:.{IMP_AMPLITUDE_DECIMALS}f}"
        slope = baseline["level_per_step"]
        if slope == 0:
            rule = f"scale the underlying pattern's deviations from the fixed level {value} units by a factor of {factor}. "
        else:
            direction = "increases" if slope > 0 else "decreases"
            rule = (f"scale the underlying pattern's deviations from a baseline by a factor of {factor}. "
                    f"The baseline is {value} units at step {s} and {direction} by {abs(slope):.{IMP_AMPLITUDE_DECIMALS}f} units per step. ")
        return (head + rule + "Keep each value on the same side of this baseline. "
                "The pattern's timing and background noise were unchanged.")
    if level == 1:
        # Absolute shift/period instructions do not use the L2 reference statistic.
        assert family in ("shift", "frequency"), family
        return text.imp_event_sentence(ev, d)
    return extension.imp_context(family, ev, d, frac) if family == "amplitude" else text.imp_context_v1(ev, d, frac)
