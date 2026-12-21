"""Sample amplitude changes and equal-size shifts with distinct durations."""

from collections import Counter

import numpy as np

from ..bases import observed_stats, render_ad, sample_ad_base, template
from ..util import rng_for
from .config import AD_L_MAX, AD_L_MIN, BASE_SHAPE, BASES, DISCORD_MIN, MIN_CYCLES
from .salience import discord_ratios

SEED = 20260923
MAX_ATTEMPTS = 400
ANCHOR = {f: "centre" if f in ("sine", "harmonic", "trend_sine") else "lower_envelope" for f in BASES}
GROUP = {"amplitude": "AM-FACTOR", "duration": "TM-DURATION"}
TRANSFORMATION = {"amplitude": "magnitude", "duration": "temporal"}
EVENT_FAMILY = {"amplitude": "amplitude", "duration": "shift"}
STATISTIC = {"amplitude": "range", "duration": "interval"}
PARAM = {"amplitude": "factor", "duration": "duration"}
AMP_PAIRS = [(0.5, 1.5), (0.5, 2.5), (1.5, 2.5)]
DUR_PAIRS = [(0.5, 1.0), (0.5, 2.0), (1.0, 2.0)]
STD_SHIFT_MAX = 0.6
AMP_CYCLES_AD = 2
MIN_SIGMA_EFFECT = 5.0


def schedule(j):
    """Direction, 'A (the target) is the smaller value', value pair and time order from the scene index: 7 / 7 over 14 scenes."""
    sign = (1, -1)[j % 2]
    a_small = (j // 2) % 2 == 0 if j < 12 else j % 2 == 1
    pair = (j // 4) % 3 if j < 12 else (1, 2, 0)[(j - 12) % 3]
    target_first = (j + j // 2) % 2 == 0
    return sign, a_small, pair, target_first


def align_centre_sample(base, rng):
    """Choose phase0 so that one sample per cycle lies exactly at the midpoint of the sampled extremes (the observable centre line).
    Used only for smooth families anchored on the centre line."""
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
            P = (
                18 if harmonic else int(rng.choice([12, 14, 16]))
            )  # even: half an interval is a whole number of steps
        base = sample_ad_base(base_family, P, AD_L_MAX, rng)
        jitter_seed = int(rng.integers(0, 2**31))
        L = int(rng.integers(max(AD_L_MIN, MIN_CYCLES * P), AD_L_MAX + 1))
        base["L"] = L
        if anchor == "centre":
            align_centre_sample(base, rng)
        usual, centre, swing_latent = render_ad(base, jitter_seed=jitter_seed)
        swing, c_off = observed_stats(base, swing_latent)
        centre = centre + c_off
        if case == "amplitude":
            fa, fb = AMP_PAIRS[pair]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            D = AMP_CYCLES_AD * P
            A, B = ({"family": "amplitude", "anchor": anchor, "factor": f, "D": D} for f in (fa, fb))
            origin = origin_of(centre, swing, anchor)
        else:
            fa, fb = DUR_PAIRS[pair]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            amount = float(rng.uniform(0.6, 1.2) * swing)
            A, B = ({"family": "shift", "sign": sign, "amount": amount, "D": round(f * P)} for f in (fa, fb))
        order = ["T", "O"] if target_first else ["O", "T"]
        gaps = [2 * P, int(1.5 * P), int(0.75 * P)]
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
        if (
            case == "duration" and min(ratios) < DISCORD_MIN
        ):  # z-normalised discords do not see amplitude changes: gate those on effect size instead
            why["discord"] += 1
            continue
        if (
            case == "amplitude"
            and min(abs(ev["factor"] - 1) * swing for ev in evs) < MIN_SIGMA_EFFECT * base["noise_sigma"]
        ):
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
        seg = shown[c["span"][0] : c["span"][1] + 1]
        c["outside_usual_range_share"] = round(float(np.mean((seg > hi) | (seg < lo))), 3)
        cands.append(c)
    if case == "amplitude":
        dev = [abs(c["factor"] - 1) for c in cands]
        salient = None if abs(dev[0] - dev[1]) < 1e-9 else bool(dev[0] > dev[1])
        direction = "reduced" if cands[0]["factor"] < 1 else "increased"
    else:
        salient = bool(cands[0]["D"] > cands[1]["D"])
        direction = "up" if sign > 0 else "down"
    rows = []
    for role, target, frac in (("E", 0, None), ("R", 0, fa), ("O", 1, None)):
        requested = cands[target]
        answer = dict(zip(("start", "end"), requested["span"]))
        item_direction = (
            ("reduced" if requested["factor"] < 1 else "increased")
            if role == "O" and case == "amplitude"
            else direction
        )
        tg = {
            "transformation": TRANSFORMATION[case],
            "capability_group": GROUP[case],
            "event_family": EVENT_FAMILY[case],
            "scene_family": case,
            "side": None,
            "information_mode": {"E": "explicit", "R": "relative", "O": "swapped"}[role],
            "statistic": STATISTIC[case] if role == "R" else None,
            "base_family": base_family,
            "base_shape": BASE_SHAPE[base_family],
            "direction": item_direction,
            "target_first_in_time": bool(cands[target]["s"] < cands[1 - target]["s"]),
            "target_more_salient": None if salient is None else (not salient if target == 1 else salient),
            "candidate_ratio": round(max(fa, fb) / min(fa, fb), 3),
            "scaling_anchor": anchor,
        }
        rows.append(
            {
                "id": f"{scene_id}_{role}",
                "version": "",
                "subset": "AD",
                "scene_id": scene_id,
                "pair_id": scene_id,
                "role": role,
                "case": case,
                "tags": tg,
                "target_parameter": PARAM[case],
                "reference_fraction": frac,
                "base_family": base_family,
                "L": int(L),
                "P": int(P),
                "context": "",
                "series": [float(v) for v in shown],
                "answer": answer,
                "target_idx": target,
                "is_null": False,
                "candidates": cands,
                "fractions": {"A": fa, "B": fb},
                "boundary_version": "generation-interval",
                "private": {
                    "base": base,
                    "jitter_seed": jitter_seed,
                    "scale_mean": mu,
                    "scale_std": sd,
                    "swing_displayed": swing_disp,
                    "swing_raw": swing,
                    "swing_latent_scale": swing_latent,
                    "centre_offset_raw": c_off,
                    "noise_sigma_displayed": base["noise_sigma"] / sd,
                    "std_shift": float(sd / clean.std() - 1),
                    "usual_signal_displayed": [float(v) for v in np.round(usual_disp, 4)],
                    "centre_line_displayed": [float(v) for v in np.round((centre - mu) / sd, 4)],
                    "scaling_origin_displayed": [float(v) for v in np.round((origin - mu) / sd, 4)]
                    if origin is not None
                    else None,
                    "full_mean_displayed": [float(v) for v in np.round((mean - mu) / sd, 4)],
                    "event_free_series": [float(v) for v in np.round((clean - mu) / sd, 4)],
                    "events_raw": evs,
                    "noise_raw": noise.tolist(),
                    "attempts": attempt + 1,
                },
            }
        )
    return rows
