"""Sample paired level shifts, flat segments, clipping episodes and frequency changes.

Clipping starts with the original placement to reproduce the base and random
draws. The final application windows are sampled in bounding.py.
"""

from collections import Counter

import numpy as np

from ..bases import observed_stats, render_ad, sample_ad_base
from ..util import rng_for
from .config import AD_L_MAX, AD_L_MIN, BASE_SHAPE, BASES, DISCORD_MIN, MIN_CYCLES, SEED
from .events import apply_additive, make_event, rate_multiplier, realize
from .salience import discord_ratios

TARGET_PARAM = {"SH-AMOUNT": "amount", "FR-PERIOD": "period", "FL-LEVEL": "level", "BD-BOUND": "bound"}
TRANSFORMATION = {"amount": "magnitude", "period": "temporal", "level": "magnitude", "bound": "magnitude"}
STATISTIC = {"amount": "range", "period": "interval", "level": "envelope", "bound": "envelope"}
AD_CELLS = [
    ("SH-AMOUNT", "shift", None),
    ("FR-PERIOD", "frequency", None),
    ("FL-LEVEL", "flat", None),
    ("BD-BOUND", "bounding", None),
]
CELL_INDEX = {c: i for i, c in enumerate(AD_CELLS)}
MAX_ATTEMPTS = 600
STD_SHIFT_MAX, STD_SHIFT_RANGE = 0.25, 0.6
FREQ_TYPES = [(12, (0.5, 1 / 3)), (18, (0.5, 1 / 3)), (18, (0.5, 2 / 9))]
FRACS_AD = {
    "amount": [(0.5, 1.0), (0.5, 1.5), (1.0, 1.5)],
    "level": [(0.25, 0.5), (0.5, 1.0), (0.25, 1.0)],
    "bound": [(0.25, 0.5), (-0.5, -0.25), (-0.25, 0.5), (-0.5, 0.25), (-0.25, 0.25)],
}
MIN_CLIP_SIGMA, MIN_CLIP_SWING = 5.0, 0.1


def displayed(ev, scale):
    out = dict(ev)
    for key in ("amount", "rate", "margin", "bound", "level"):
        if key in out and out[key] is not None:
            out[key] = round(float(out[key]) / scale, 2)
    return out


def beyond(usual, centre, bound, side):
    level = centre + (bound if side == "upper" else -bound)
    return usual > level if side == "upper" else usual < level


def run_around(mask, i):
    """Contiguous True run of `mask` containing index i, as (start, end_exclusive)."""
    if not mask[i]:
        return None
    s, e = i, i + 1
    while s > 0 and mask[s - 1]:
        s -= 1
    while e < len(mask) and mask[e]:
        e += 1
    return s, e


def bounding_run(usual, centre, side, bound, from_step, P):
    """The first extremum at or after `from_step` and the run of the usual signal beyond the bound around it."""
    lo, hi = from_step, min(from_step + P, len(usual) - 1)
    if hi - lo < 4:
        return None
    seg = usual[lo:hi]
    peak = lo + int(np.argmax(seg) if side == "upper" else np.argmin(seg))
    mask = beyond(usual, centre, bound, side)
    run = run_around(mask, peak)
    if run is None or run[0] == 0 or run[1] >= len(usual):
        return None
    return run


def build_scene(cell, j):
    pi = (j // 4) % 3  # fraction pair from the scene index
    group, family, side = cell
    if family == "bounding" and side is None:
        side = ("upper", "lower")[j % 2]
    sign, a_small = (1, -1)[j % 2], (j // 2) % 2 == 0
    scene_id = f"ad_{CELL_INDEX[cell]:02d}_{j:02d}"
    base_family = BASES[(j + CELL_INDEX[cell] + 3) % len(BASES)]
    param = TARGET_PARAM[group]
    why = Counter()
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(SEED, f"{scene_id}|a{attempt}")
        harmonic = base_family == "harmonic"  # harmonic shapes need >= 18 steps per cycle
        if family == "frequency":
            P = FREQ_TYPES[j % 3][0]
            if harmonic and P < 18:
                P = 18  # New scene indices can combine harmonic with the 12-step schedule.
        elif (
            family == "bounding"
        ):  # clipped runs of 4..0.8P steps need wider features than P <= 16 gives on pulse-like bases
            P = int(rng.integers(18, 22))
        else:
            P = 18 if harmonic else int(rng.integers(12, 17))
        base = sample_ad_base(base_family, P, AD_L_MAX, rng)
        jitter_seed = int(rng.integers(0, 2**31))
        L = int(rng.integers(max(AD_L_MIN, MIN_CYCLES * P), AD_L_MAX + 1))
        base["L"] = L
        usual, centre, swing_latent = render_ad(base, jitter_seed=jitter_seed)
        swing, c_off = observed_stats(
            base, swing_latent
        )  # usual range / centre line of the SAMPLED signal (what an observer can measure)
        centre = centre + c_off
        if family == "bounding":
            fa, fb = FRACS_AD["bound"][
                (pi + attempt // 40) % len(FRACS_AD["bound"])
            ]  # a cap above the centre line has no 4-step run on narrow bumps: rotate the pair after 40 failed layouts
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            sp = {
                "A": {"bound": fa * swing / 2},
                "B": {"bound": fb * swing / 2},
                "fractions": {"A": fa, "B": fb},
            }
        elif family == "flat":  # hold at a level relative to the centre line
            fa, fb = FRACS_AD["level"][pi]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            D = int(rng.integers(8, 17))
            sp = {
                "A": {"level": fa * swing / 2, "D": D, "sign": sign, "anchor": "centre"},
                "B": {"level": fb * swing / 2, "D": D, "sign": sign, "anchor": "centre"},
                "fractions": {"A": fa, "B": fb},
            }
        elif family == "shift":
            fa, fb = FRACS_AD["amount"][pi]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            D = int(rng.integers(max(6, P // 2), P + 1))
            sp = {
                "A": {"amount": fa * swing, "D": D, "sign": sign},
                "B": {"amount": fb * swing, "D": D, "sign": sign},
                "fractions": {"A": fa, "B": fb},
            }
        else:  # frequency
            _, (fa, fb) = FREQ_TYPES[j % 3]
            if j % 3 != 2 and (fa < fb) != a_small:  # type 2 keeps A = 1/2
                fa, fb = fb, fa
            sp = {
                "A": {"period": round(fa * P), "D": P},
                "B": {"period": round(fb * P), "D": P},
                "fractions": {"A": fa, "B": fb},
            }
        order = (
            ["T", "O"] if (j + j // 2) % 2 == 0 else ["O", "T"]
        )  # target first in time in half of every cell's scenes
        gaps = [2 * P, int(1.5 * P), int(0.75 * P)]
        cursor, events, ok = 0, {}, True
        for idx, name in enumerate(order):
            params = dict(sp["A"] if name == "T" else sp["B"])
            cursor += gaps[idx] + int(rng.integers(0, P // 2 + 1))
            if family == "bounding":
                run = bounding_run(usual, centre, side, params["bound"], cursor, P)
                if run is None or not 4 <= run[1] - run[0] <= int(0.8 * P):
                    ok = False
                    break
                params["D"] = run[1] - run[0]
                ev = make_event(family, side, run[0], params)
            else:
                ev = make_event(family, side, cursor, params)
            events[name] = ev
            cursor = ev["s"] + ev["extent"]
        if not ok or cursor + gaps[2] > L:
            why["placement"] += 1
            continue
        evs = [events["T"], events["O"]]
        if family == "bounding":
            shallow = False
            for ev in evs:
                seg = slice(ev["s"], ev["s"] + ev["D"])
                level = centre[seg] + (ev["bound"] if side == "upper" else -ev["bound"])
                cut = float(np.max(usual[seg] - level if side == "upper" else level - usual[seg]))
                shallow |= cut < max(MIN_CLIP_SIGMA * base["noise_sigma"], MIN_CLIP_SWING * swing)
            if shallow:
                why["shallow clip"] += 1
                continue
        track, _, _ = render_ad(base, rate_multiplier(L, P, evs), jitter_seed=jitter_seed)
        mean = track.copy()
        censor = apply_additive(mean, usual, centre, swing, evs)
        noise = rng.normal(0, base["noise_sigma"], L)
        x = realize(mean, censor, noise)
        clean = usual + noise
        mu, sd = float(x.mean()), float(x.std())
        if abs(sd / clean.std() - 1) > (
            STD_SHIFT_RANGE if family in ("range_excursion", "shift") else STD_SHIFT_MAX
        ):
            why["std shift"] += 1
            continue
        shown = np.round((x - mu) / sd, 2)
        supports = [(ev["s"], ev["s"] + ev["extent"] - 1) for ev in evs]
        ratios = discord_ratios(shown, P, supports)
        if min(ratios) < DISCORD_MIN:
            why["discord"] += 1
            continue
        break
    else:
        raise RuntimeError((scene_id, "no scene within the limits", dict(why)))
    fa, fb = sp["fractions"]["A"], sp["fractions"]["B"]
    cands = [displayed(events["T"], sd), displayed(events["O"], sd)]
    usual_disp = (usual - mu) / sd
    lo, hi = float(usual_disp.min()), float(usual_disp.max())
    for ev, raw, r in zip(cands, evs, ratios):
        ev["span"] = [int(ev["s"]), int(ev["s"] + ev["extent"] - 1)]
        ev["span_visible"] = list(ev["span"])
        ev["discord_ratio"] = round(float(r), 3)
        seg = shown[ev["span"][0] : ev["span"][1] + 1]
        ev["outside_usual_range_share"] = round(float(np.mean((seg > hi) | (seg < lo))), 3)
    swing_disp = swing / sd
    rows = []
    for role, target, frac in (("E", 0, None), ("R", 0, fa), ("O", 1, None)):
        answer = dict(zip(("start", "end"), cands[target]["span"]))
        info_mode = {"E": "explicit", "R": "relative", "O": "swapped"}[role]
        tg = {
            "transformation": TRANSFORMATION[param],
            "capability_group": group,
            "event_family": family,
            "side": side,
            "information_mode": info_mode,
            "statistic": STATISTIC[param] if role == "R" else None,
            "base_family": base_family,
            "base_shape": BASE_SHAPE[base_family],
            "direction": ("up" if cands[0].get("sign", 1) > 0 else "down") if "sign" in cands[0] else None,
            "target_first_in_time": bool(cands[target]["s"] < cands[1 - target]["s"]),
            "target_more_salient": bool(cands[target]["discord_ratio"] > cands[1 - target]["discord_ratio"]),
            "candidate_ratio": round(float(max(abs(fa), abs(fb)) / min(abs(fa), abs(fb))), 3)
            if np.sign(fa) == np.sign(fb)
            else None,
        }
        rows.append(
            {
                "id": f"{scene_id}_{role}",
                "version": "",
                "subset": "AD",
                "scene_id": scene_id,
                "pair_id": scene_id,
                "role": role,
                "tags": tg,
                "target_parameter": param,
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
                "boundary_version": "generation-interval; span_visible = effect >= 20% of peak",
                "private": {
                    "noise_raw": noise.tolist(),
                    "events_raw": evs,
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
                    "event_free_series": [float(v) for v in np.round((clean - mu) / sd, 4)],
                    "attempts": attempt + 1,
                },
            }
        )
    return rows
