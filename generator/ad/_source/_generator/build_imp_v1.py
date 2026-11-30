#!/usr/bin/env python3
"""IMP set of Final_2027ICLR (final v1): four event families, the event interval always stated in steps.

Family and the ability category it carries (the R mode names the family's statistic of the usual pattern):
  shift      quantitative  the whole pattern moved by an amount   R: a fraction of the usual range
  frequency  temporal      the repetition interval changes        R: a ratio of the usual interval
  flat       constraint    the value is held at a level           R: relative to the centre line and the envelopes
  bounding   constraint    readings are capped / floored          R: the same vocabulary
The usual range, the envelopes and the centre line are OBSERVABLE statistics: extremes of the usual signal at the
sampled steps of one cycle (bases.observed_stats), not of the continuous shape between samples. The observed part
is the usual signal plus noise only; the event lies inside the missing block with >= 2 usual steps on either side.
Every scene yields E (number), R (same value as a fraction; identical input and GT), N (no event; same observations),
and the scenes in S_SCENES also yield S (another fraction; identical input, different GT). Direction, "A is the
smaller fraction" and the fraction pair follow the scene index, so nothing depends on which scenes survived the gates.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import text
from bases import observed_stats, render_imp, sample_imp_base
from build_imp import make_event
from events import apply_additive, clipped_fraction, extent, q, rate_multiplier, realize
from spec import BASES, IMP_FAMILIES, IMP_GAPS, IMP_L_MAX, IMP_L_MIN, IMP_SCENES, K_IMP, OUT, SEED
from util import decimals_for, rng_for, sha, write_json, write_jsonl

DATA = OUT / "imp"
IMP_VERSION = "final-2027iclr-imp-v1"
MAX_ATTEMPTS = 300
S_SCENES = (0, 3, 4, 7, 8, 11)           # swapped items: 3 up / 3 down, both A-smaller states, every fraction pair twice
GROUP = {"shift": "SH-AMOUNT", "frequency": "FR-PERIOD", "flat": "FL-LEVEL", "bounding": "BD-BOUND"}
PARAM = {"shift": "amount", "frequency": "period", "flat": "level", "bounding": "bound"}
TRANSFORMATION = {"shift": "quantitative", "frequency": "temporal", "flat": "constraint", "bounding": "constraint"}
STATISTIC = {"shift": "range", "frequency": "interval", "flat": "envelope", "bounding": "envelope"}
BASE_SHAPE = {"sine": "smooth", "harmonic": "smooth", "rectified_sine": "smooth", "trend_sine": "drift",
              "exp_rise_decay": "pulse", "pulse_train": "pulse", "asym_bimodal": "pulse"}
# fraction pairs (A, B); pair = (j // 4) % 3, so each pair serves four scenes of a family
FRACS = {"amount": [(.25, .5), (.5, .75), (.25, .75)],               # shift, in usual ranges
         "level": [(.25, .5), (.5, 1.0), (.25, 1.0)],                # hold height from the centre line towards an envelope (1 = at the envelope)
         "bound": [(.25, .5), (-.25, .5), (-.5, .25)]}               # same scale; negative = past the centre line
FAST_RATIOS = (.5, 1 / 3, .25)           # faster scenes: new / usual interval over ONE usual interval (net phase change 1, 2, 3 cycles)
SLOW_PAIR = (2.0, .5)                    # slower scenes: A = twice the interval over two usual intervals (one slow cycle), B = half
FREQ_PERIODS = (12, 16, 20)
GAP_OF = {j: IMP_GAPS[j % 3] for j in range(12)}                                  # shift / flat / bounding: 24, 32, 48, 24, ...
FREQ_GAP_OF = {0: 24, 2: 24, 4: 24, 6: 24, 8: 32, 10: 48, 1: 32, 3: 32, 5: 32, 7: 48, 9: 48, 11: 48}   # fast scenes (even j) fit 24, slow ones need 32 (P = 12) or 48
MIN_FAST_PERIOD = 4


def choose(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def schedule(j):
    """sign (direction), A-is-smaller, pair index — all from the scene index."""
    return (1, -1)[j % 2], (j // 2) % 2 == 0, (j // 4) % 3


def scene_params(family, S, P, grid, rng, j):
    sign, a_small, pi = schedule(j)
    if family == "frequency":
        if sign > 0:
            valid = [r for r in FAST_RATIOS if abs(r * P - round(r * P)) < 1e-9 and round(r * P) >= MIN_FAST_PERIOD]
            pairs = [(valid[a], valid[b]) for a in range(len(valid)) for b in range(a + 1, len(valid))]
            if not pairs:
                return None
            fa, fb = pairs[pi % len(pairs)]
            if (fa < fb) != a_small:
                fa, fb = fb, fa
            D = P
        else:
            (fa, fb), D = SLOW_PAIR, 2 * P
        A, B = ({"period": int(round(f * P)), "D": D} for f in (fa, fb))
        return {"A": A, "B": B, "fractions": {"A": fa, "B": fb}}
    param = PARAM[family]
    base = {"shift": {"D": int(rng.integers(10, 17)), "sign": sign},
            "flat": {"D": int(rng.integers(8, 17)), "sign": sign, "anchor": "centre"},
            "bounding": {"D": int(rng.integers(max(8, int(.6 * P)), min(P, 20) + 1))}}[family]
    fa, fb = FRACS[param][pi]

    def value(f):
        return q(f * S if param == "amount" else f * S / 2, grid)
    A, B = dict(base, **{param: value(fa)}), dict(base, **{param: value(fb)})
    if A[param] == B[param]:
        return None
    if (fa < fb) != a_small:
        A, B, fa, fb = B, A, fb, fa
    return {"A": A, "B": B, "fractions": {"A": fa, "B": fb}}


def direction(family, ev, P):
    if family == "bounding":
        return None
    if family == "frequency":
        return "faster" if ev["period"] < P else "slower"
    return "up" if ev["sign"] > 0 else "down"


def build_scene(family, j):
    side = ("upper", "lower")[j % 2] if family == "bounding" else None
    ci = IMP_FAMILIES.index(family)
    scene_id = f"imp_{ci:02d}_{j:02d}"
    base_family = BASES[(j + ci) % len(BASES)]
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(SEED, f"{scene_id}|a{attempt}")
        if family == "frequency":
            slow = j % 2 == 1
            P = 20 if base_family == "harmonic" else (12 if slow and FREQ_GAP_OF[j] == 32 else choose(rng, (16, 20) if slow else FREQ_PERIODS))
        else:
            P = int(rng.integers(12, 29))
            if base_family == "harmonic":
                P = max(P, 18)
        probe = sample_imp_base(base_family, P, IMP_L_MAX, rng)        # shape, R, level, phase and slope (slope rescaled once L is known)
        S, c_off = observed_stats(probe, probe["R"])                     # usual range and centre offset of the SAMPLED signal
        sigma = float(rng.uniform(.02, .04) * S)
        d = decimals_for(sigma)
        grid = 10.0 ** -d
        sp = scene_params(family, S, P, grid, rng, j)
        if sp is None:
            continue
        ext = {k: extent(make_event(family, side, 0, sp[k])) for k in ("A", "B")}
        W = FREQ_GAP_OF[j] if family == "frequency" else GAP_OF[j]         # scheduled, so every family has 4 scenes per gap length
        if W < max(ext.values()) + 4:
            continue
        lead, tail = int(np.ceil(1.5 * P)) + int(rng.integers(2, 7)), P + int(rng.integers(2, 7))
        L = int(rng.integers(max(lead + W + tail, IMP_L_MIN, 4 * W), IMP_L_MAX + 1))
        gs = int(rng.integers(lead, L - tail - W + 1))
        ge = gs + W
        s = gs + int(rng.integers(2, W - max(ext.values()) - 1))            # >= 2 usual steps before and after the event
        targets = {k: make_event(family, side, s, sp[k]) for k in ("A", "B")}
        base = dict(probe, L=L, slope=probe["slope"] * (IMP_L_MAX - 1) / (L - 1))
        usual, centre = render_imp(base)
        centre = centre + c_off                                          # observable centre line: midpoint of the sampled extremes
        noise = rng.normal(0, sigma, L)
        ok, variants = True, {"N": {"mean": usual.copy(), "censor": [], "truth": usual + noise}}
        for k in ("A", "B"):
            ev = targets[k]
            if family == "bounding":
                f = clipped_fraction(usual, centre, ev)
                if f * ev["D"] < 1 or (1 - f) * ev["D"] < 2:               # some readings clipped, some not
                    ok = False
                    break
            track, _ = render_imp(base, rate_multiplier(L, P, [ev]))
            mean = track.copy()
            censor = apply_additive(mean, usual, centre, S, [ev])
            variants[k] = {"mean": mean, "censor": censor, "truth": realize(mean, censor, noise)}
        if not ok:
            continue
        observed = np.ones(L, bool)
        observed[gs:ge] = False
        for k in ("A", "B"):
            if not np.allclose(variants[k]["truth"][observed], variants["N"]["truth"][observed]):
                raise RuntimeError((scene_id, "the event leaks outside the missing block"))
        if np.allclose(variants["A"]["truth"][gs:ge], variants["B"]["truth"][gs:ge]) or np.allclose(variants["A"]["truth"][gs:ge], variants["N"]["truth"][gs:ge]):
            continue
        break
    else:
        raise RuntimeError((scene_id, "no layout found"))
    shown = [round(float(v), d) if o else None for v, o in zip(variants["N"]["truth"], observed)]
    norm = float(np.ptp([v for v in shown if v is not None]))
    param = PARAM[family]
    items = [("E", "A", None), ("R", "A", sp["fractions"]["A"]), ("N", "N", None)]
    if j in S_SCENES:
        items.append(("S", "B", sp["fractions"]["B"]))
    rows = []
    for role, variant, frac in items:
        v = variants[variant]
        if variant == "N":
            roi, context, tgt = np.ones(W, bool), text.IMP_NONE, None
        else:
            tgt = targets[variant]
            roi = np.zeros(W, bool)
            roi[tgt["s"] - gs: tgt["s"] - gs + tgt["extent"]] = True
            context = text.imp_context_v1(tgt, d, frac)
        censor = [{"s": c[0] - gs, "e": c[1] - gs, "side": c[2], "level": c[3].tolist()} for c in v["censor"]]
        info_mode = {"E": "explicit", "R": "relative", "S": "swapped", "N": "none"}[role]
        none = role == "N"
        tags = {"transformation": "none" if none else TRANSFORMATION[family], "capability_group": "NONE" if none else GROUP[family],
                "event_family": "none" if none else family, "side": None if none else side, "information_mode": info_mode,
                "statistic": STATISTIC[family] if role in ("R", "S") else None, "base_family": base_family, "base_shape": BASE_SHAPE[base_family],
                "gap_length": W, "roi_share": round(float(roi.mean()), 3), "direction": None if none else direction(family, tgt, P)}
        rows.append({
            "id": f"{scene_id}_{role}", "version": IMP_VERSION, "subset": "IMP", "scene_id": scene_id, "pair_id": scene_id, "role": role,
            "tags": tags, "target_parameter": None if none else param, "reference_fraction": frac,
            "gt_variant": variant, "primary_metric": "RCRPS", "interval_convention": "half_open",
            "input": {"values": shown, "gap": [gs, ge], "decimals": d, "context": context},
            "private": {"noise": noise.tolist(), "base": base, "sigma": sigma, "target": tgt, "fractions": sp["fractions"], "roi_mask": roi.tolist(),
                        "gt_mean": v["mean"][gs:ge].tolist(), "gt_censor": censor, "truth": v["truth"][gs:ge].tolist(),
                        "usual_signal": usual.tolist(), "centre_line": centre.tolist(), "swing": S, "swing_latent": probe["R"], "centre_offset": c_off,
                        "normalization": 1.0 / norm, "full_mean": v["mean"].tolist()}})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--scenes", type=int, default=IMP_SCENES, help="scenes per family")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for fam in IMP_FAMILIES for j in range(args.scenes) for r in build_scene(fam, j)]
    prompts = [{"id": r["id"], "track": "IMP", "mode": "tagged", "dataset_version": IMP_VERSION, "n": K_IMP, "temperature": 1.0, "top_p": 1.0,
                "top_k": -1, "max_tokens": 12288 + 12 * (r["input"]["gap"][1] - r["input"]["gap"][0]), "chat_template_kwargs": {"enable_thinking": False},
                "messages": text.imp_prompt_v4(r["input"]["context"], r["input"]["values"], r["input"]["gap"], r["input"]["decimals"])} for r in rows]
    files = {"subset.jsonl": rows, "inputs.jsonl": [{"id": r["id"], **r["input"]} for r in rows],               # model-facing: no tags
             "tags.jsonl": [{"id": r["id"], "scene_id": r["scene_id"], "role": r["role"], "tags": r["tags"]} for r in rows], "prompts.jsonl": prompts}
    for name, content in files.items():
        write_jsonl(args.out / name, content)
    scenes = [r for r in rows if r["role"] == "E"]
    L = [len(r["input"]["values"]) for r in scenes]
    ev_len = {fam: [r["private"]["target"]["extent"] for r in scenes if r["tags"]["event_family"] == fam] for fam in IMP_FAMILIES}
    summary = {"version": IMP_VERSION, "seed": SEED, "items": len(rows), "scenes": len(scenes), "scenes_per_family": args.scenes, "swap_scenes_per_family": len(S_SCENES),
               "items_by_role": dict(Counter(r["role"] for r in rows)),
               "items_by_tag": {k: dict(Counter(str(r["tags"][k]) for r in rows)) for k in ("transformation", "information_mode", "statistic", "event_family", "side", "direction", "base_family", "base_shape", "gap_length")},
               "gap_by_family": {fam: dict(Counter(r["tags"]["gap_length"] for r in scenes if r["tags"]["event_family"] == fam)) for fam in IMP_FAMILIES},
               "length_min_median_max": [min(L), float(np.median(L)), max(L)],
               "event_length_by_family": {k: [min(v), float(np.median(v)), max(v)] for k, v in ev_len.items()},
               "roi_share_min_median_max": [min(r["tags"]["roi_share"] for r in scenes), float(np.median([r["tags"]["roi_share"] for r in scenes])), max(r["tags"]["roi_share"] for r in scenes)],
               "model_inference_performed": False}
    write_json(args.out / "summary.json", summary)
    here = Path(__file__).parent
    write_json(args.out / "manifest.json", {"version": IMP_VERSION, "artifact_sha256": {n: sha(args.out / n) for n in (*files, "summary.json")},
                                            "code_sha256": {n: sha(here / n) for n in ("build_imp_v1.py", "build_imp.py", "text.py", "events.py", "bases.py", "spec.py", "util.py")}})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
