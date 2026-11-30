#!/usr/bin/env python3
"""AD set of Final_2027ICLR (no reference events, no point family, no TM-POSITION).

One scene = one standardized series (160-256 steps, fixed sampling phases, trend, noise) holding two
candidate deviations of one family that differ in the target parameter only. Items per scene:
  E  the target value as a number            -> candidate T
  R  the same value relative to the usual pattern (a fraction of its range / interval / envelope) -> T
  N  a number that fits neither candidate    -> no deviation to report
  O  the other candidate's number (every scene) -> candidate O

AD-specific rules (from the first human review): a bounded segment is the contiguous run in which
the usual signal lies beyond the bound, so the labelled interval is exactly what can be seen;
frequency segments last one usual interval (half or one for the duration cells) and the phase is
not required to return to its usual course; a drift must total at least 0.35 of the usual range.
Every candidate also carries `span_visible` (effect >= 20% of its peak) for boundary analysis.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import text
from bases import observed_stats, render_ad, sample_ad_base
from build_ad import TASK, discord_ratios
from build_imp import make_event
from build_imp_stat import BASE_SHAPE, FRACS, scene_params
from build_imp_stat import STATISTIC as _STATISTIC, TRANSFORMATION as _TRANSFORMATION
from events import RECOVERY_STEPS, apply_additive, extent, rate_multiplier, realize, return_steps, trend_profile
from spec import AD_L_MAX, AD_L_MIN, BASES, CELLS, N_AD, OUT, SEED, TARGET_PARAM, TS, VERSION
from util import rng_for, sha, write_json, write_jsonl



DATA = OUT / "ad"
TRANSFORMATION = dict(_TRANSFORMATION, amount="quantitative", level="constraint")   # final v1 (2026-09-22): level shift = quantitative, hold = constraint like IMP
STATISTIC = dict(_STATISTIC, amount="range", level="envelope")
# final v1: the same four families as IMP, one cell each (bounding alternates cap / floor by scene index); TM-DURATION and RG-MARGIN dropped
AD_CELLS = [("SH-AMOUNT", "shift", None), ("FR-PERIOD", "frequency", None), ("FL-LEVEL", "flat", None), ("BD-BOUND", "bounding", None)]
CELL_INDEX = {c: i for i, c in enumerate(AD_CELLS)}
SCENES_PER_CELL = 12
O_SCENES = tuple(range(SCENES_PER_CELL))           # every scene supports E/O pair correctness as the primary AD metric
MAX_ATTEMPTS = 600
DISCORD_MIN, STD_SHIFT_MAX, STD_SHIFT_RANGE = 1.3, 0.25, 0.6
MIN_CYCLES = 12                                  # every series shows at least this many usual cycles (review of 2026-09-22: P 24-28 left too few)
# frequency scene types by j % 3: (usual interval, candidate ratios (A, B), no-deviation ratio). Every requested interval (4, 6, 9)
# is an answer in some scenes and null in others, so the number alone does not tell presence. Type 2 keeps A = 1/2 (B = 2/9 has no
# fraction wording and only appears as an explicit number in O items).
FREQ_TYPES = [(12, (.5, 1 / 3), .75), (18, (.5, 1 / 3), 2 / 9), (18, (.5, 2 / 9), 1 / 3)]
FRACS_AD = dict(FRACS, amount=[(.5, 1.0), (.5, 1.5), (1.0, 1.5)], level=[(.25, .5), (.5, 1.0), (.25, 1.0)], bound=[(.25, .5), (-.5, -.25), (-.25, .5), (-.5, .25), (-.25, .25)], rate=[(.5, 1.0), (.5, 1.5), (1.0, 1.5)], duration=[(.5, 1.0), (1.0, 1.5), (.5, 1.5)], bound_duration=[(.25, .5)])
FREQ_PAIRS_AD = [((.5, 1.0), (1 / 3, 1.0))]      # speed-ups only, D = one usual interval; a 1.5x slow-down over one interval was invisible in review
MIN_FAST_PERIOD = 4
FREQ_DUR_AD = (.5, (.5, 1.0))
MIN_DRIFT_TOTAL = 0.35                           # of the usual range
MIN_CLIP_SIGMA, MIN_CLIP_SWING = 5.0, 0.10       # a bound must cut this far into the usual signal (review: a floor at the trough itself was invisible)
KEY = {"amount": "amount", "rate": "rate", "period": "period", "margin": "margin", "bound": "bound", "level": "level", "duration": "D"}
RULES = ("The following time series follows a usual signal, a recurring periodic pattern, plus ordinary background noise.\n"
         "The displayed values are standardized. The series contains segments that deviate from the usual signal.\n"
         "Intervals include both endpoints.")


def third_fraction(param, fa, fb, P, family=None, j=0):
    """A value fitting neither candidate (ratio >= 1.5 from both, same sign): frequency uses the fixed speed-up of
    FREQ_NONE; otherwise the admissible values rotate with the scene index, so the no-deviation values spread over
    the same range as the answerable ones instead of always being the farthest value."""
    if param == "period":
        return FREQ_NONE.get(P)
    pool = ([.25, .5, .75] if family == "bounding" else [.5, 1.0, 1.5, 2.0]) if param == "duration" else sorted({x for pair in FRACS_AD[param] for x in pair})
    pool = [c for c in pool if c not in (fa, fb)]

    def dist(c):
        return min(abs(np.log(abs(c) / abs(f))) if np.sign(c) == np.sign(f) else 9 for f in (fa, fb))
    ok = [c for c in pool if dist(c) >= np.log(1.5) - 1e-9]
    return ok[(j // 2) % len(ok)] if ok else None


def article(noun):
    return "an" if noun[0] in "aeiou" else "a"


def criterion(ev, group, mode, frac):
    ev = dict(ev, start_known=False)
    fam = ev["family"]
    art = article(text.noun(ev))
    if group == "TM-DURATION":
        pc = text.stat_param_clause(ev, 2, None)
        dur = text.stat_duration(ev, frac, form="ing")
        if fam == "trend":
            return f"{art} {text.noun(ev)} in which the extra amount {pc}, {dur},{text.trend_fallback(ev, frac is not None)}"
        return f"{art} {text.noun(ev)} {dur} in which {pc}"
    pc = text.stat_param_clause(ev, 2, frac)
    if fam == "trend":
        if frac is not None:
            head, tail = pc.split(", reaching ")
            return f"{art} {text.noun(ev)} in which the extra amount {head} for {ev['D']} steps, reaching {tail}{text.trend_fallback(ev, False)}"
        return f"{art} {text.noun(ev)} in which the extra amount {pc} for {ev['D']} steps,{text.trend_fallback(ev, False)}"
    return f"{art} {text.noun(ev)} in which {pc}"


def ad_context(ev, group, mode, frac):
    """<context> text: rules, the description of the one deviation to report (number or fraction), the family clause, the definition."""
    fam = ev["family"]
    return (RULES + "\nReport only the deviation that matches this description: " + text.ad_criterion_v1(ev, 2, None if mode == "explicit" else frac) + "."
            + text.AD_CLAUSE[fam] + "\nEvery other deviation is part of normal operation and must NOT be reported.\n"
            + text.IMP_DEFINITION[text.IMP_FAMILY_DEF[fam]])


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


def level_for_run(usual, centre, side, from_step, P, D):
    """Bound offset from the centre line whose run around the extremum has exactly D steps: the level
    is lowered from the extremum towards the opposite extreme of that cycle until the run reaches D."""
    lo, hi = from_step, min(from_step + P, len(usual) - 1)
    if hi - lo < 4:
        return None
    seg = usual[lo:hi]
    peak = lo + int(np.argmax(seg) if side == "upper" else np.argmin(seg))
    top = float(abs(usual[peak] - centre[peak]))
    bottom = float(abs((seg.min() if side == "upper" else seg.max()) - centre[peak]))
    for k in range(1, 800):
        bound = top - (top + bottom) * k / 800                     # from just below the extremum down past the centre line
        run = run_around(beyond(usual, centre, bound, side), peak)
        if run is None or run[0] == 0 or run[1] >= len(usual):
            continue
        if run[1] - run[0] == D:
            return bound, run
        if run[1] - run[0] > D:
            return None
    return None


def visible_span(ev, spec_raw):
    """Steps where the event's effect is at least 20% of its peak (trend); the interval itself otherwise."""
    if ev["family"] == "trend":
        prof = np.abs(trend_profile(spec_raw))
        on = np.flatnonzero(prof >= .2 * prof.max())
        return [int(ev["s"] + on[0]), int(ev["s"] + on[-1])]
    return list(ev["span"])


def build_scene(cell, j):
    with_other = True
    pi = (j // 4) % 3                                          # fraction pair from the scene index (balances the no-deviation values)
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
        harmonic = base_family == "harmonic"                     # harmonic shapes need >= 18 steps per cycle
        if family == "frequency":
            P = FREQ_TYPES[j % 3][0]
            if harmonic and P < 18:
                P = 18  # New scene indices can combine harmonic with the 12-step schedule.
        elif family == "bounding":                                # clipped runs of 4..0.8P steps need wider features than P <= 16 gives on pulse-like bases
            P = int(rng.integers(18, 22))
        else:
            P = 18 if harmonic else int(rng.integers(12, 17))
        base = sample_ad_base(base_family, P, AD_L_MAX, rng)
        jitter_seed = int(rng.integers(0, 2 ** 31))
        L = int(rng.integers(max(AD_L_MIN, MIN_CYCLES * P), AD_L_MAX + 1))
        base["L"] = L
        usual, centre, swing_latent = render_ad(base, jitter_seed=jitter_seed)
        swing, c_off = observed_stats(base, swing_latent)          # usual range / centre line of the SAMPLED signal (what an observer can measure)
        centre = centre + c_off
        if family == "bounding":
            sp = None
            if param == "bound":
                fa, fb = FRACS_AD["bound"][(pi + attempt // 40) % len(FRACS_AD["bound"])]   # a cap above the centre line has no 4-step run on narrow bumps: rotate the pair after 40 failed layouts
                if (fa < fb) != a_small:
                    fa, fb = fb, fa
                sp = {"A": {"bound": fa * swing / 2}, "B": {"bound": fb * swing / 2}, "fractions": {"A": fa, "B": fb}}
            else:
                fa, fb = FRACS_AD["bound_duration"][0]
                if (fa < fb) != a_small:
                    fa, fb = fb, fa
                if abs(fa * P - round(fa * P)) > 1e-9 or abs(fb * P - round(fb * P)) > 1e-9:
                    why["params"] += 1
                    continue
                sp = {"A": {"D": int(round(fa * P))}, "B": {"D": int(round(fb * P))}, "fractions": {"A": fa, "B": fb}}
        elif family == "flat":                                    # hold at a level relative to the centre line (IMP v1 rule)
            fa, fb = FRACS_AD["level"][pi]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            D = int(rng.integers(8, 17))
            sp = {"A": {"level": fa * swing / 2, "D": D, "sign": sign, "anchor": "centre"}, "B": {"level": fb * swing / 2, "D": D, "sign": sign, "anchor": "centre"},
                  "fractions": {"A": fa, "B": fb}}
        elif family == "shift":
            if param == "amount":
                fa, fb = FRACS_AD["amount"][pi]
                if (fa < fb) != a_small:
                    fa, fb = fb, fa
                D = int(rng.integers(max(6, P // 2), P + 1))
                sp = {"A": {"amount": fa * swing, "D": D, "sign": sign}, "B": {"amount": fb * swing, "D": D, "sign": sign}, "fractions": {"A": fa, "B": fb}}
            else:
                fa, fb = FRACS_AD["duration"][int(rng.integers(len(FRACS_AD["duration"])))]
                if (fa < fb) != a_small:
                    fa, fb = fb, fa
                if abs(fa * P - round(fa * P)) > 1e-9 or abs(fb * P - round(fb * P)) > 1e-9:
                    why["params"] += 1
                    continue
                amount = float(rng.uniform(.5, 1.0) * swing)
                sp = {"A": {"amount": amount, "D": int(round(fa * P)), "sign": sign}, "B": {"amount": amount, "D": int(round(fb * P)), "sign": sign}, "fractions": {"A": fa, "B": fb}}
        else:                                                       # frequency
            _, (fa, fb), f_none = FREQ_TYPES[j % 3]
            if j % 3 != 2 and (fa < fb) != a_small:                  # type 2 keeps A = 1/2
                fa, fb = fb, fa
            sp = {"A": {"period": int(round(fa * P)), "D": P}, "B": {"period": int(round(fb * P)), "D": P}, "fractions": {"A": fa, "B": fb}, "none": f_none}
        order = ["T", "O"] if (j + j // 2) % 2 == 0 else ["O", "T"]     # target first in time in half of every cell's scenes
        gaps = [2 * P, int(1.5 * P), int(.75 * P)]
        cursor, events, ok = 0, {}, True
        for idx, name in enumerate(order):
            params = dict(sp["A"] if name == "T" else sp["B"])
            cursor += gaps[idx] + int(rng.integers(0, P // 2 + 1))
            if family == "bounding":
                if param == "bound":
                    run = bounding_run(usual, centre, side, params["bound"], cursor, P)
                    if run is None or not 4 <= run[1] - run[0] <= int(.8 * P):
                        ok = False
                        break
                    params["D"] = run[1] - run[0]
                else:
                    found = level_for_run(usual, centre, side, cursor, P, params["D"])
                    if found is None:
                        ok = False
                        break
                    params["bound"], run = found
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
        if abs(sd / clean.std() - 1) > (STD_SHIFT_RANGE if family in ("range_excursion", "shift") else STD_SHIFT_MAX):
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
        ev["span_visible"] = visible_span(ev, raw)
        ev["discord_ratio"] = round(float(r), 3)
        seg = shown[ev["span"][0]:ev["span"][1] + 1]
        ev["outside_usual_range_share"] = round(float(np.mean((seg > hi) | (seg < lo))), 3)
    swing_disp = swing / sd
    items = [("E", 0, None), ("R", 0, fa)]
    fc = sp["none"] if param == "period" else third_fraction(param, fa, fb, P, family, j)
    if fc is not None:
        items.append(("N", None, fc))
    if with_other:
        items.append(("O", 1, None))
    rows = []
    for role, target, frac in items:
        ev_c = None
        if role == "N":
            ev_c = dict(cands[0])
            if param == "rate":
                ev_c["rate"] = round(fc * swing_disp / ev_c["D"], 2)
            elif param == "bound":
                ev_c["bound"] = round(fc * swing_disp / 2, 2)
            elif param == "level":
                ev_c["level"] = round(fc * swing_disp / 2, 2)
            elif param in ("margin", "amount"):
                ev_c[param] = round(fc * swing_disp, 2)
            elif param == "period":
                ev_c["period"] = int(round(fc * P))
            else:
                ev_c["D"] = int(round(fc * P))
                if family == "trend":
                    ev_c["m"] = RECOVERY_STEPS if ev_c.get("recovery") == "halving" else return_steps(ev_c["D"])
            ctx = ad_context(ev_c, group, "explicit", None)
        else:
            ctx = ad_context(cands[target], group, "explicit" if frac is None else "relative", frac)
        answer = {"start": None, "end": None} if target is None else dict(zip(("start", "end"), cands[target]["span"]))
        info_mode = {"E": "explicit", "R": "relative", "N": "none", "O": "swapped"}[role]
        tg = {"transformation": TRANSFORMATION[param], "capability_group": group, "event_family": family, "side": side,
              "information_mode": info_mode, "statistic": STATISTIC[param] if role == "R" else None, "base_family": base_family,
              "base_shape": BASE_SHAPE[base_family], "direction": ("up" if cands[0].get("sign", 1) > 0 else "down") if "sign" in cands[0] else None,
              "target_first_in_time": None if target is None else bool(cands[target]["s"] < cands[1 - target]["s"]),
              "target_more_salient": None if target is None else bool(cands[target]["discord_ratio"] > cands[1 - target]["discord_ratio"]),
              "candidate_ratio": round(float(max(abs(fa), abs(fb)) / min(abs(fa), abs(fb))), 3) if np.sign(fa) == np.sign(fb) else None}
        rows.append({"id": f"{scene_id}_{role}", "version": VERSION, "subset": "AD", "scene_id": scene_id, "pair_id": scene_id, "role": role, "tags": tg,
                     "none_event": ev_c, "target_parameter": param, "reference_fraction": frac, "base_family": base_family, "L": int(L), "P": int(P),
                     "context": ctx, "series": [float(v) for v in shown], "answer": answer, "target_idx": target, "is_null": target is None,
                     "candidates": cands, "fractions": {"A": fa, "B": fb, "none": fc}, "boundary_version": "generation-interval; span_visible = effect >= 20% of peak",
                     "private": {"noise_raw": noise.tolist(), "events_raw": evs, "base": base, "jitter_seed": jitter_seed, "scale_mean": mu, "scale_std": sd, "swing_displayed": swing_disp,
                                 "swing_raw": swing, "swing_latent_scale": swing_latent, "centre_offset_raw": c_off, "noise_sigma_displayed": base["noise_sigma"] / sd, "std_shift": float(sd / clean.std() - 1),
                                 "usual_signal_displayed": [float(v) for v in np.round(usual_disp, 4)],
                                 "centre_line_displayed": [float(v) for v in np.round((centre - mu) / sd, 4)],
                                 "event_free_series": [float(v) for v in np.round((clean - mu) / sd, 4)], "attempts": attempt + 1}})
    return rows


def prompt_for(row, mode="tagged"):
    series = "\n".join(", ".join(f"{i}:{row['series'][i]:.2f}" for i in range(s, min(s + 16, row["L"]))) for s in range(0, row["L"], 16))
    user = ("I have a time series anomaly detection task for you.\n\n<context>\n" + row["context"] + "\n</context>\n\n"
            "Here is the time series in index:value format:\n<series>\n" + series + "\n</series>\n\n" + TASK[mode])
    return [{"role": "system", "content": "You are a useful time series anomaly detection assistant."}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--scenes", type=int, default=SCENES_PER_CELL)
    ap.add_argument("--modes", default="tagged")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for cell in AD_CELLS for j in range(args.scenes) for r in build_scene(cell, j)]
    prompts = [{"id": r["id"], "track": "AD", "mode": mode, "dataset_version": VERSION, "n": N_AD, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                "max_tokens": 12288 if mode == "tagged" else 2048, "chat_template_kwargs": {"enable_thinking": False}, "messages": prompt_for(r, mode)}
               for r in rows for mode in args.modes.split(",")]
    public = [{"id": r["id"], "series": r["series"], "context": r["context"]} for r in rows]          # model-facing: no tags
    tagfile = [{"id": r["id"], "scene_id": r["scene_id"], "role": r["role"], "tags": r["tags"]} for r in rows]
    files = {"instances.jsonl": rows, "inputs.jsonl": public, "tags.jsonl": tagfile, "prompts.jsonl": prompts}
    for name, content in files.items():
        write_jsonl(args.out / name, content)
    scenes = [r for r in rows if r["role"] == "E"]
    events = [c for r in scenes for c in r["candidates"]]
    summary = {"version": VERSION, "seed": SEED, "items": len(rows), "scenes": len(scenes), "cells": len(AD_CELLS), "scenes_per_cell": args.scenes, "other_scenes_per_cell": args.scenes,
               "items_by_role": dict(Counter(r["role"] for r in rows)),
               "items_by_tag": {k: dict(Counter(str(r["tags"][k]) for r in rows)) for k in ("transformation", "information_mode", "statistic", "event_family", "base_family", "base_shape")},
               "length_min_median_max": [min(r["L"] for r in scenes), float(np.median([r["L"] for r in scenes])), max(r["L"] for r in scenes)],
               "event_length_min_median_max": [min(c["extent"] for c in events), float(np.median([c["extent"] for c in events])), max(c["extent"] for c in events)],
               "candidate_discord_min_median": [min(c["discord_ratio"] for c in events), float(np.median([c["discord_ratio"] for c in events]))],
               "candidates_partly_outside_usual_range": float(np.mean([c["outside_usual_range_share"] > 0 for c in events])),
               "scene_attempts_mean_max": [float(np.mean([r["private"]["attempts"] for r in scenes])), max(r["private"]["attempts"] for r in scenes)],
               "model_inference_performed": False}
    write_json(args.out / "summary.json", summary)
    here = Path(__file__).parent
    write_json(args.out / "manifest.json", {"version": VERSION, "artifact_sha256": {n: sha(args.out / n) for n in (*files, "summary.json")},
                                            "code_sha256": {n: sha(here / n) for n in ("build_ad_stat.py", "build_ad.py", "build_imp_stat.py", "build_imp.py", "text.py", "events.py", "bases.py", "spec.py", "util.py")}})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
