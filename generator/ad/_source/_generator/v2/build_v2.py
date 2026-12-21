#!/usr/bin/env python3
"""v2 extension of Final_2027ICLR: the NEW requirements only, generated under the final v1 rules. v1 files stay untouched.

  task  case       axis          items      event
  IMP   amplitude  quantitative  E / R / N  one full usual cycle inside the missing block is scaled about an explicit anchor
  IMP   trend      quantitative  E / R      a ramp of extra slope over one usual cycle inside the block; the reached offset is retained afterwards
  AD    amplitude  quantitative  E / R / N / O  two segments with different factors; N asks for a third factor, O selects the other segment
  AD    duration   temporal      E / R / N / O  equal-amount shifts with different durations; N asks for a third duration, O selects the other segment

Shared v1 rules: at most 256 steps, IMP blocks of 24 / 32 / 48 steps with >= 2 usual steps beside the event, AD series with at least
12 usual cycles (P <= 21), fixed sampling phases, observable statistics (bases.observed_stats), the v1 prompt layouts and budgets,
tags only in tags.jsonl. E gives the target as a number; R gives it relative to the usual pattern (amplitude: a multiple of the usual
range; trend: the offset reached at the last ramp step as a fraction of the usual range; duration: a multiple of the usual interval).
Amplitude E states the resulting range in units, so its E / R contrast (absolute range versus factor) is reported apart from the others.
Scaling anchor by base family: the centre line for sine / harmonic / trend_sine, the lower envelope for the pulse-like shapes; the
switch samples lie exactly on the anchor, so scaling adds no boundary jump. Requested values rotate between the answer and the
no-deviation role across scenes (factors 0.5 / 1.5 / 2.5, durations 0.5 / 1 / 2 usual intervals): a number alone does not tell presence.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
sys.path.insert(0, str(CORE))
import text  # noqa: E402
from bases import observed_stats, render_ad, render_imp, sample_ad_base, sample_imp_base, template  # noqa: E402
from build_ad import discord_ratios  # noqa: E402
from build_ad_stat import DISCORD_MIN, MIN_CYCLES, RULES as AD_RULES, prompt_for  # noqa: E402
from build_imp_v1 import BASE_SHAPE  # noqa: E402
from spec import AD_L_MAX, AD_L_MIN, BASES, IMP_GAPS, IMP_L_MAX, IMP_L_MIN, K_IMP, N_AD, TS  # noqa: E402
from util import decimals_for, rng_for, sha, write_json, write_jsonl  # noqa: E402

OUT = HERE / "evalsets"
SEED = 20260923
IMP_VERSION, AD_VERSION = "final-2027iclr-imp-v2ext-v1", "final-2027iclr-ad-v2ext-v1"
SCENES = 14                                                  # 7 base families x 2
MAX_ATTEMPTS = 400
IMP_CASES, AD_CASES = ("amplitude", "trend"), ("amplitude", "duration")
ANCHOR = {f: ("centre" if f in ("sine", "harmonic", "trend_sine") else "lower_envelope") for f in BASES}
GROUP = {"amplitude": "AM-FACTOR", "trend": "TR-RATE", "duration": "TM-DURATION"}
TRANSFORMATION = {"amplitude": "quantitative", "trend": "quantitative", "duration": "temporal"}
EVENT_FAMILY = {"amplitude": "amplitude", "trend": "trend", "duration": "shift"}
STATISTIC = {"amplitude": "range", "trend": "range", "duration": "interval"}
PARAM = {"amplitude": "factor", "trend": "rate", "duration": "duration"}
IMP_AMP_FACTORS = (.5, 1.5)                                  # by scene parity: 7 reduced / 7 increased
TREND_FRACS = (.5, 1.0)                                      # offset reached at the last ramp step, in usual ranges
AMP_PAIRS = [((.5, 1.5), 2.5), ((.5, 2.5), 1.5), ((1.5, 2.5), .5)]      # (candidate factors, no-deviation factor); ratios >= 1.5 throughout
DUR_PAIRS = [((.5, 1.0), 2.0), ((.5, 2.0), 1.0), ((1.0, 2.0), .5)]      # in usual intervals
AMP_FACTORS_ALL, DUR_FRACS_ALL = (.5, 1.5, 2.5), (.5, 1.0, 2.0)
RANGE_WORDS = {.5: "half the usual range", 1.0: "the full usual range", 1.5: "one and a half times the usual range", 2.5: "two and a half times the usual range"}
INTERVAL_WORDS = {.5: "half a usual interval", 1.0: "one usual interval", 2.0: "two usual intervals"}
STD_SHIFT_MAX = 0.6                                          # as for v1 level shifts
AMP_CYCLES_AD = 2
MIN_SIGMA_EFFECT = 5.0                                       # |factor - 1| x usual range must exceed this many noise sigmas
V2_DEF_ENVELOPES = ("The upper and lower envelopes are the usual signal's highest and lowest values within one cycle, and the centre line is their midpoint; "
                    "all three follow any gradual drift. The usual range is the distance between the upper and lower envelopes, so it excludes that drift.")
IMP_DEFS = {"amplitude": V2_DEF_ENVELOPES, "trend": V2_DEF_ENVELOPES}
AD_DEFS = {"amplitude": V2_DEF_ENVELOPES, "duration": text.IMP_DEFINITION["interval"]}
AD_CLAUSE = {"centre": " Its centre line, shape and repetition interval were unchanged, and its usual amplitude resumed afterwards.",
             "lower_envelope": " Its lower envelope, shape and repetition interval were unchanged, and its usual amplitude resumed afterwards.",
             "duration": " Its shape and timing were unchanged."}


def schedule(j):
    """Direction, 'A (the target) is the smaller value', value pair and time order from the scene index: 7 / 7 over 14 scenes."""
    sign = (1, -1)[j % 2]
    a_small = (j // 2) % 2 == 0 if j < 12 else j % 2 == 1
    pair = (j // 4) % 3 if j < 12 else (1, 2, 0)[(j - 12) % 3]
    target_first = (j + j // 2) % 2 == 0
    return sign, a_small, pair, target_first


def words(f, table):
    for k, v in table.items():
        if abs(k - f) < 1e-9:
            return v
    raise KeyError(f)


def align_centre_sample(base, rng):
    """Choose phase0 so that one sample per cycle lies exactly at the midpoint of the sampled extremes (the observable centre line).
    From the capability_extension_v2 pilot; used for the centre-anchored (smooth) families only."""
    P = base["P"]

    def residual(phase):
        v = template(base["family"], np.asarray(phase)[..., None] + np.arange(P) / P, base["shape"])
        return v[..., 0] - (v.min(axis=-1) + v.max(axis=-1)) / 2

    grid = np.linspace(0, 1, 513)
    r = residual(grid)
    brackets = np.flatnonzero(r[:-1] * r[1:] <= 0)
    if not len(brackets):
        raise ValueError("no sampled centre crossing")
    k = int(rng.choice(brackets))
    lo, hi = grid[k], grid[k + 1]
    for _ in range(60):
        mid = (lo + hi) / 2
        if float(residual(lo)) * float(residual(mid)) <= 0:
            hi = mid
        else:
            lo = mid
    base["phase0"] = float(((lo + hi) / 2 - int(rng.integers(P)) / P) % 1)


def origin_of(centre, S, anchor):
    return centre if anchor == "centre" else centre - S / 2


def crossings(usual, origin, S, lo, hi):
    """Steps t in [lo, hi) at which the usual signal lies on the anchor."""
    return [int(t) for t in range(lo, hi) if abs(usual[t] - origin[t]) <= 1e-7 * S]


# ---------------------------------------------------------------- sentences (v1 style: what happened and where, then the value)
def amplitude_sentence(ev, d, frac):
    s, last = ev["s"], ev["s"] + ev["D"] - 1
    amount = f"{text.fmt(ev['range'], d)} units" if frac is None else words(frac, RANGE_WORDS)
    if ev["anchor"] == "centre":
        return (f"From step {s} through step {last}, the pattern's deviations from its centre line were scaled by one common factor, "
                f"so that over that interval the distance between its upper and lower envelopes became {amount}; its centre line, shape and timing were unchanged.")
    return (f"From step {s} through step {last}, the pattern's heights above its lower envelope were scaled by one common factor, "
            f"so that over that interval the distance between its upper and lower envelopes became {amount}; its lower envelope, shape and timing were unchanged.")


def trend_sentence(ev, d, frac):
    s, last = ev["s"], ev["s"] + ev["D"] - 1
    word = "upward" if ev["sign"] > 0 else "downward"
    growth = (f"by an extra {text.fmt(ev['rate'], d)} units at each step" if frac is None
              else f"by the same extra amount at each step, reaching {words(frac, RANGE_WORDS)} at step {last}")
    return (f"From step {s} through step {last}, the whole pattern drifted {word} from its usual course {growth}: the offset was one such amount "
            f"at step {s}, twice that at step {s + 1}, and so on. From step {last + 1} on, the offset reached at step {last} was retained and the "
            "usual pattern continued on top of it; its shape, amplitude and timing were unchanged throughout.")


def imp_context(case, ev, d, frac):
    return (amplitude_sentence(ev, d, frac) if case == "amplitude" else trend_sentence(ev, d, frac)) + " " + IMP_DEFS[case]


def ad_criterion(case, ev, frac):
    if case == "amplitude":
        amount = f"{text.fmt(ev['range'], 2)} units" if frac is None else words(frac, RANGE_WORDS)
        if ev["anchor"] == "centre":
            return ("a segment in which the pattern's deviations from its centre line were scaled by one common factor, "
                    f"so that within it the distance between its upper and lower envelopes became {amount}")
        return ("a segment in which the pattern's heights above its lower envelope were scaled by one common factor, "
                f"so that within it the distance between its upper and lower envelopes became {amount}")
    dur = f"{ev['D']} steps" if frac is None else words(frac, INTERVAL_WORDS)
    shifted = "upward" if ev["sign"] > 0 else "downward"
    return f"a level shift lasting {dur} in which the whole pattern was shifted {shifted} by {text.fmt(ev['amount'], 2)} units"


def ad_context(case, ev, frac):
    clause = AD_CLAUSE[ev["anchor"]] if case == "amplitude" else AD_CLAUSE["duration"]
    return (AD_RULES + "\nReport only the deviation that matches this description: " + ad_criterion(case, ev, frac) + "." + clause
            + "\nEvery other deviation is part of normal operation and must NOT be reported.\n" + AD_DEFS[case])


# ---------------------------------------------------------------- IMP
def build_imp_scene(case, j):
    sign, _, _, _ = schedule(j)
    base_family = BASES[j % len(BASES)]
    harmonic = base_family == "harmonic"
    anchor = ANCHOR[base_family] if case == "amplitude" else None
    scene_id = f"imp_{case[:2]}_{j:02d}"
    W = IMP_GAPS[j % 3]
    margin = 4 if case == "amplitude" else 6                # 2 usual steps before; after: 2 usual steps (amplitude) / >= 4 retained-offset steps (trend)
    hi = min(24, W - margin)
    if harmonic and hi < 18:
        raise RuntimeError((scene_id, "a harmonic base needs P >= 18; assign it a wider block"))
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(SEED, f"{scene_id}|a{attempt}")
        P = 18 if harmonic else int(rng.integers(12, hi + 1))
        probe = sample_imp_base(base_family, P, IMP_L_MAX, rng)
        if anchor == "centre":
            align_centre_sample(probe, rng)
        S0, _ = observed_stats(probe, probe["R"])
        sigma = float(rng.uniform(.02, .04) * S0)
        d = decimals_for(sigma)
        grid = 10.0 ** -d
        frac = None if case == "amplitude" else (TREND_FRACS[(j // 2) % 2] if j < 12 else TREND_FRACS[j % 2])
        unit = 2 * grid if case == "amplitude" else grid * P / frac       # usual range on a grid where factor x range (amplitude) or the rate frac x range / P (trend) is exact
        probe["R"] *= (unit * max(1, round(S0 / unit))) / S0
        S, c_off = observed_stats(probe, probe["R"])
        lead, tail = int(np.ceil(1.5 * P)) + int(rng.integers(2, 7)), P + int(rng.integers(2, 7))
        L = int(rng.integers(max(lead + W + tail, IMP_L_MIN, 4 * W), IMP_L_MAX + 1))
        gs = int(rng.integers(lead, L - tail - W + 1))
        ge = gs + W
        base = dict(probe, L=L, slope=probe["slope"] * (IMP_L_MAX - 1) / (L - 1))
        usual, centre = render_imp(base)
        centre = centre + c_off
        D = P
        origin = None
        if case == "amplitude":
            origin = origin_of(centre, S, anchor)
            starts = crossings(usual, origin, S, gs + 2, ge - D - 1)      # s + D <= ge - 2
            if not starts:
                continue
            s = starts[int(rng.integers(len(starts)))]
            f = IMP_AMP_FACTORS[j % 2]
            ev = {"family": "amplitude", "s": s, "D": D, "extent": D, "anchor": anchor, "factor": f, "range": f * S}
            mean = usual.copy()
            mean[s:s + D] = origin[s:s + D] + f * (usual[s:s + D] - origin[s:s + D])
            frac = f
        else:
            s = gs + int(rng.integers(2, W - D - 4 + 1))                   # s + D <= ge - 4
            rate = round(frac * S / D / grid) * grid                         # on the display grid AND D x rate = frac x S: E and R specify the same ramp
            assert abs(D * rate - frac * S) <= 1e-9 * S, (scene_id, "rate not exact")
            ev = {"family": "trend", "s": s, "D": D, "extent": W - (s - gs), "sign": sign, "rate": rate, "total": D * rate}
            mean = usual + sign * rate * np.clip(np.arange(L) - s + 1, 0, D)
        noise = rng.normal(0, sigma, L)
        truth, usual_truth = mean + noise, usual + noise
        observed = np.ones(L, bool)
        observed[gs:ge] = False
        if case == "amplitude" and not np.allclose(truth[observed], usual_truth[observed]):
            raise RuntimeError((scene_id, "the event leaks outside the missing block"))
        if np.allclose(mean[gs:ge], usual[gs:ge]):
            continue
        break
    else:
        raise RuntimeError((scene_id, "no layout found"))
    shown = [round(float(v), d) if o else None for v, o in zip(truth, observed)]
    norm = float(np.ptp([v for v in shown if v is not None]))
    roi = np.zeros(W, bool)
    roi[s - gs:s - gs + ev["extent"]] = True
    items = [("E", None), ("R", frac)] + ([("N", None)] if case == "amplitude" else [])
    rows = []
    for role, fr in items:
        none = role == "N"
        if none:
            ctx, m, tr, r_mask, tgt, full = text.IMP_NONE, usual[gs:ge], usual_truth[gs:ge], np.ones(W, bool), None, usual
        else:
            ctx, m, tr, r_mask, tgt, full = imp_context(case, ev, d, fr), mean[gs:ge], truth[gs:ge], roi, ev, mean
        info = {"E": "explicit", "R": "relative", "N": "none"}[role]
        if none:
            direction = None
        elif case == "amplitude":
            direction = "reduced" if ev["factor"] < 1 else "increased"
        else:
            direction = "up" if sign > 0 else "down"
        tags = {"transformation": "none" if none else TRANSFORMATION[case], "capability_group": "NONE" if none else GROUP[case],
                "event_family": "none" if none else EVENT_FAMILY[case], "scene_family": case, "side": None, "information_mode": info,
                "statistic": STATISTIC[case] if role == "R" else None, "base_family": base_family, "base_shape": BASE_SHAPE[base_family],
                "gap_length": W, "roi_share": round(float(r_mask.mean()), 3), "direction": direction,
                "scaling_anchor": anchor if (case == "amplitude" and not none) else None, "persistent": bool(case == "trend" and not none)}
        if none:
            instruction = {"kind": "none"}
        elif case == "amplitude":
            instruction = {"kind": "amplitude", "s": s, "e": s + D, "scaling_anchor": anchor, **({"factor": fr} if fr is not None else {"range": ev["range"]})}
        else:
            instruction = {"kind": "trend", "s": s, "e": s + D, "sign": sign, **({"range_at_end": fr} if fr is not None else {"rate": ev["rate"]})}
        rows.append({"id": f"{scene_id}_{role}", "version": IMP_VERSION, "subset": "IMP", "scene_id": scene_id, "pair_id": scene_id, "role": role, "case": case,
                     "tags": tags, "target_parameter": None if none else PARAM[case], "reference_fraction": fr, "gt_variant": "N" if none else "A",
                     "primary_metric": "RCRPS", "interval_convention": "half_open",
                     "input": {"values": shown, "gap": [gs, ge], "decimals": d, "context": ctx}, "instruction": instruction,
                     "private": {"base": base, "sigma": sigma, "target": tgt, "fractions": {"A": frac}, "roi_mask": r_mask.tolist(), "gt_mean": m.tolist(),
                                 "gt_censor": [], "truth": tr.tolist(), "usual_signal": usual.tolist(), "centre_line": centre.tolist(), "swing": S,
                                 "swing_latent": base["R"], "centre_offset": c_off, "normalization": 1.0 / norm, "full_mean": full.tolist(),
                                 "noise": noise.tolist(), "scaling_origin": origin.tolist() if origin is not None else None}})
    return rows


# ---------------------------------------------------------------- AD
def build_ad_scene(case, j):
    sign, a_small, pair, target_first = schedule(j)
    base_family = BASES[j % len(BASES)]
    harmonic = base_family == "harmonic"
    anchor = ANCHOR[base_family] if case == "amplitude" else None
    scene_id = f"ad_{case[:2]}_{j:02d}"
    why = Counter()
    origin = None
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(SEED, f"{scene_id}|a{attempt}")
        if case == "amplitude":
            P = 18 if harmonic else int(rng.integers(12, 17))
        else:
            P = 18 if harmonic else int(rng.choice([12, 14, 16]))          # even: half an interval is a whole number of steps
        base = sample_ad_base(base_family, P, AD_L_MAX, rng)
        jitter_seed = int(rng.integers(0, 2 ** 31))
        L = int(rng.integers(max(AD_L_MIN, MIN_CYCLES * P), AD_L_MAX + 1))
        base["L"] = L
        if anchor == "centre":
            align_centre_sample(base, rng)
        usual, centre, swing_latent = render_ad(base, jitter_seed=jitter_seed)
        swing, c_off = observed_stats(base, swing_latent)
        centre = centre + c_off
        if case == "amplitude":
            (fa, fb), f_none = AMP_PAIRS[pair]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            D = AMP_CYCLES_AD * P
            A, B = ({"family": "amplitude", "anchor": anchor, "factor": f, "D": D} for f in (fa, fb))
            origin = origin_of(centre, swing, anchor)
        else:
            (fa, fb), f_none = DUR_PAIRS[pair]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            amount = float(rng.uniform(.6, 1.2) * swing)
            A, B = ({"family": "shift", "sign": sign, "amount": amount, "D": int(round(f * P))} for f in (fa, fb))
        order = ["T", "O"] if target_first else ["O", "T"]
        gaps = [2 * P, int(1.5 * P), int(.75 * P)]
        cursor, events, ok = 0, {}, True
        for idx, name in enumerate(order):
            params = dict(A if name == "T" else B)
            cursor += gaps[idx] + int(rng.integers(0, P // 2 + 1))
            if case == "amplitude":
                starts = crossings(usual, origin, swing, cursor, min(cursor + P, L))
                if not starts:
                    ok = False
                    break
                s = starts[0]
            else:
                s = cursor
            events[name] = dict(params, s=int(s), extent=int(params["D"]))
            cursor = s + params["D"]
        if not ok or cursor + gaps[2] > L:
            why["placement"] += 1
            continue
        evs = [events["T"], events["O"]]
        mean = usual.copy()
        for ev in evs:
            sl = slice(ev["s"], ev["s"] + ev["D"])
            if case == "amplitude":
                mean[sl] = origin[sl] + ev["factor"] * (usual[sl] - origin[sl])
            else:
                mean[sl] += ev["sign"] * ev["amount"]
        noise = rng.normal(0, base["noise_sigma"], L)
        x, clean = mean + noise, usual + noise
        mu, sd = float(x.mean()), float(x.std())
        if abs(sd / clean.std() - 1) > STD_SHIFT_MAX:
            why["std shift"] += 1
            continue
        shown = np.round((x - mu) / sd, 2)
        supports = [(ev["s"], ev["s"] + ev["D"] - 1) for ev in evs]
        ratios = discord_ratios(shown, P, supports)
        if case == "duration" and min(ratios) < DISCORD_MIN:            # z-normalised discords do not see amplitude changes: gate those on effect size instead
            why["discord"] += 1
            continue
        if case == "amplitude" and min(abs(ev["factor"] - 1) * swing for ev in evs) < MIN_SIGMA_EFFECT * base["noise_sigma"]:
            why["effect"] += 1
            continue
        break
    else:
        raise RuntimeError((scene_id, "no scene within the limits", dict(why)))
    swing_disp = swing / sd
    usual_disp = (usual - mu) / sd
    lo, hi = float(usual_disp.min()), float(usual_disp.max())
    cands = []
    for ev, r in zip(evs, ratios):
        c = dict(ev)
        if case == "amplitude":
            c["range"] = round(ev["factor"] * swing_disp, 2)
        else:
            c["amount"] = round(ev["amount"] / sd, 2)
        c["span"] = [ev["s"], ev["s"] + ev["D"] - 1]
        c["discord_ratio"] = round(float(r), 3)
        seg = shown[c["span"][0]:c["span"][1] + 1]
        c["outside_usual_range_share"] = round(float(np.mean((seg > hi) | (seg < lo))), 3)
        cands.append(c)
    none_event = {k: v for k, v in cands[0].items() if k in ("family", "anchor", "factor", "range", "D", "sign", "amount")}
    if case == "amplitude":
        none_event.update(factor=f_none, range=round(f_none * swing_disp, 2))
    else:
        none_event.update(D=int(round(f_none * P)))
    if case == "amplitude":
        dev = [abs(c["factor"] - 1) for c in cands]
        salient = None if abs(dev[0] - dev[1]) < 1e-9 else bool(dev[0] > dev[1])
        direction = "reduced" if cands[0]["factor"] < 1 else "increased"
    else:
        salient = bool(cands[0]["D"] > cands[1]["D"])
        direction = "up" if sign > 0 else "down"
    rows = []
    for role, target, frac in (("E", 0, None), ("R", 0, fa), ("N", None, f_none), ("O", 1, None)):
        requested = none_event if target is None else cands[target]
        ctx = ad_context(case, requested, None if target is None else frac)
        answer = {"start": None, "end": None} if target is None else dict(zip(("start", "end"), requested["span"]))
        item_direction = ("reduced" if requested["factor"] < 1 else "increased") if role == "O" and case == "amplitude" else direction
        tg = {"transformation": TRANSFORMATION[case], "capability_group": GROUP[case], "event_family": EVENT_FAMILY[case], "scene_family": case, "side": None,
              "information_mode": {"E": "explicit", "R": "relative", "N": "none", "O": "swapped"}[role], "statistic": STATISTIC[case] if role == "R" else None,
              "base_family": base_family, "base_shape": BASE_SHAPE[base_family], "direction": item_direction,
              "target_first_in_time": None if target is None else bool(cands[target]["s"] < cands[1-target]["s"]),
              "target_more_salient": None if target is None or salient is None else (not salient if target == 1 else salient),
              "candidate_ratio": round(max(fa, fb) / min(fa, fb), 3), "scaling_anchor": anchor}
        rows.append({"id": f"{scene_id}_{role}", "version": AD_VERSION, "subset": "AD", "scene_id": scene_id, "pair_id": scene_id, "role": role, "case": case,
                     "tags": tg, "none_event": none_event if target is None else None, "target_parameter": PARAM[case], "reference_fraction": frac,
                     "base_family": base_family, "L": int(L), "P": int(P), "context": ctx, "series": [float(v) for v in shown], "answer": answer,
                     "target_idx": target, "is_null": target is None, "candidates": cands, "fractions": {"A": fa, "B": fb, "none": f_none},
                     "boundary_version": "generation-interval",
                     "private": {"base": base, "jitter_seed": jitter_seed, "scale_mean": mu, "scale_std": sd, "swing_displayed": swing_disp, "swing_raw": swing,
                                 "swing_latent_scale": swing_latent, "centre_offset_raw": c_off, "noise_sigma_displayed": base["noise_sigma"] / sd,
                                 "std_shift": float(sd / clean.std() - 1), "usual_signal_displayed": [float(v) for v in np.round(usual_disp, 4)],
                                 "centre_line_displayed": [float(v) for v in np.round((centre - mu) / sd, 4)],
                                 "scaling_origin_displayed": [float(v) for v in np.round((origin - mu) / sd, 4)] if origin is not None else None,
                                 "full_mean_displayed": [float(v) for v in np.round((mean - mu) / sd, 4)],
                                 "event_free_series": [float(v) for v in np.round((clean - mu) / sd, 4)], "events_raw": evs, "noise_raw": noise.tolist(),
                                 "attempts": attempt + 1}})
    return rows


# ---------------------------------------------------------------- files
def summarize(rows, task):
    scenes = [r for r in rows if r["role"] == "E"]
    out = {"items": len(rows), "scenes": len(scenes), "scenes_per_case": dict(Counter(r["case"] for r in scenes)),
           "items_by_role": dict(Counter(r["role"] for r in rows)),
           "items_by_tag": {k: dict(Counter(str(r["tags"].get(k)) for r in rows)) for k in ("transformation", "capability_group", "information_mode", "statistic", "scene_family", "direction", "base_family", "scaling_anchor")}}
    if task == "imp":
        L = [len(r["input"]["values"]) for r in scenes]
        out["length_min_median_max"] = [min(L), float(np.median(L)), max(L)]
        out["gap_by_case"] = {c: dict(Counter(r["tags"]["gap_length"] for r in scenes if r["case"] == c)) for c in IMP_CASES}
        out["roi_share_min_median_max"] = [min(r["tags"]["roi_share"] for r in scenes), float(np.median([r["tags"]["roi_share"] for r in scenes])), max(r["tags"]["roi_share"] for r in scenes)]
    else:
        out["length_min_median_max"] = [min(r["L"] for r in scenes), float(np.median([r["L"] for r in scenes])), max(r["L"] for r in scenes)]
        out["period_by_case"] = {c: dict(Counter(r["P"] for r in scenes if r["case"] == c)) for c in AD_CASES}
        out["requested_value_roles"] = {c: {"answer": dict(Counter(str(r["fractions"]["A"]) for r in scenes if r["case"] == c)),
                                           "none": dict(Counter(str(r["fractions"]["none"]) for r in scenes if r["case"] == c))} for c in AD_CASES}
        out["scene_attempts_mean_max"] = [float(np.mean([r["private"]["attempts"] for r in scenes])), max(r["private"]["attempts"] for r in scenes)]
    return out


def build(out, scenes=SCENES):
    out = Path(out)
    code = {n: sha(CORE / n) for n in ("bases.py", "spec.py", "text.py", "events.py", "util.py", "build_ad_stat.py", "build_ad.py", "build_imp_v1.py")}
    code.update({"v2/build_v2.py": sha(HERE / "build_v2.py"), "synth_ad/families.py": sha(TS / "Context_in_Anomaly_Detection/synth_ad/families.py")})
    summary = {"version": {"imp": IMP_VERSION, "ad": AD_VERSION}, "seed": SEED, "scenes_per_case": scenes, "sets": {}, "model_inference_performed": False,
               "notes": ["Extension of final v1: new requirements only; evaluate together with the v1 results",
                         "IMP amplitude E/R/N and trend E/R; AD amplitude and duration E/R/N/O; O selects the other candidate with explicit wording for E/O pair consistency",
                         "v1 rules: <= 256 steps, IMP blocks 24/32/48, AD >= 12 usual cycles, observable statistics, v1 prompt layouts and budgets"]}
    for task, cases, builder, data_name in (("imp", IMP_CASES, build_imp_scene, "subset.jsonl"), ("ad", AD_CASES, build_ad_scene, "instances.jsonl")):
        rows = [r for case in cases for j in range(scenes) for r in builder(case, j)]
        dest = out / task
        dest.mkdir(parents=True, exist_ok=True)
        if task == "imp":
            prompts = [{"id": r["id"], "track": "IMP", "mode": "tagged", "dataset_version": IMP_VERSION, "n": K_IMP, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                        "max_tokens": 12288 + 12 * (r["input"]["gap"][1] - r["input"]["gap"][0]), "chat_template_kwargs": {"enable_thinking": False},
                        "messages": text.imp_prompt_v4(r["input"]["context"], r["input"]["values"], r["input"]["gap"], r["input"]["decimals"])} for r in rows]
            inputs = [{"id": r["id"], **r["input"]} for r in rows]
        else:
            prompts = [{"id": r["id"], "track": "AD", "mode": "tagged", "dataset_version": AD_VERSION, "n": N_AD, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                        "max_tokens": 12288, "chat_template_kwargs": {"enable_thinking": False}, "messages": prompt_for(r, "tagged")} for r in rows]
            inputs = [{"id": r["id"], "series": r["series"], "context": r["context"]} for r in rows]
        files = {data_name: rows, "inputs.jsonl": inputs, "prompts.jsonl": prompts,
                 "tags.jsonl": [{"id": r["id"], "scene_id": r["scene_id"], "role": r["role"], "tags": r["tags"]} for r in rows]}
        for name, content in files.items():
            write_jsonl(dest / name, content)
        summary["sets"][task] = summarize(rows, task)
        write_json(dest / "summary.json", {"version": IMP_VERSION if task == "imp" else AD_VERSION, "seed": SEED, **summary["sets"][task]})
        write_json(dest / "manifest.json", {"version": IMP_VERSION if task == "imp" else AD_VERSION,
                                            "artifact_sha256": {n: sha(dest / n) for n in (*files, "summary.json")}, "code_sha256": code})
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--scenes", type=int, default=SCENES, help="independent scenes per case (14 = 7 bases x 2)")
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.scenes), ensure_ascii=False, indent=1))
