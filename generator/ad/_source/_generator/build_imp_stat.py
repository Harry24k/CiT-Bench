#!/usr/bin/env python3
"""IMP set of Final_2027ICLR: reference quantities are statistics of the usual pattern.

The observed part is the usual signal plus noise only. Every scene yields
  E  explicit number for the target parameter,
  R  the same value as a fraction of the usual range / interval / envelope (relative; identical input and GT),
  N  no event: "nothing out of the ordinary" (same observations, GT = usual signal + noise),
and, on the first S_PER_CELL scenes of a cell,
  S  another fraction (identical input, different GT: the context-swapped control).
Every item carries tags; the score is the same RCRPS for all of them.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import text
from bases import render_imp, sample_imp_base
from build_imp import make_event
from events import apply_additive, clipped_fraction, extent, q, rate_multiplier, realize
from spec import BASES, CELLS, IMP_GAPS, IMP_L_MAX, IMP_L_MIN, K_IMP, OUT, SEED, TARGET_PARAM, VERSION
from util import decimals_for, rng_for, sha, write_json, write_jsonl

DATA = OUT / "imp"
MAX_ATTEMPTS = 300
SCENES_PER_CELL, S_PER_CELL = 5, 1
FRACS = {"rate": [(.25, .5), (.5, 1.0), (.25, 1.0)], "magnitude": [(.25, .5), (.5, .75), (.25, .75)],
         "margin": [(.125, .25), (.25, .5), (.125, .5)], "level": [(.125, .25), (.25, .5), (.125, .5)],
         "bound": [(.25, .5), (-.25, .5), (-.5, .25), (-.5, -.25), (-.25, .25)],
         "duration": [(.5, 1.0), (1.0, 1.5), (.5, 1.5)], "delay": [(.25, .5)]}
FREQ_PAIRS = [((.5, 2.0), (2 / 3, 2.0)), ((.5, 2.0), (2.0, 2.0)), ((2 / 3, 2.0), (2.0, 2.0))]   # (P' ratio, D / P), D shared
PERIODS = (12, 16, 20, 24, 28)
TRANSFORMATION = {"rate": "quantitative", "magnitude": "quantitative", "level": "quantitative", "margin": "quantitative",
                  "period": "temporal", "duration": "temporal", "delay": "temporal", "bound": "constraint"}
STATISTIC = {"rate": "range", "magnitude": "range", "level": "range", "margin": "range", "period": "interval",
             "duration": "interval", "delay": "interval", "bound": "envelope"}
BASE_SHAPE = {"sine": "smooth", "harmonic": "smooth", "rectified_sine": "smooth", "trend_sine": "drift",
              "exp_rise_decay": "pulse", "pulse_train": "pulse", "asym_bimodal": "pulse"}
NONE_CONTEXT = "There was nothing out of the ordinary in the missing part."


def choose(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def scene_params(group, family, side, S, P, grid, rng, sign, a_small, fracs=None, freq_pairs=None, freq_dur=(.5, (1.0, 2.0))):
    """A/B parameter dicts and their fractions. `sign` and `a_small` come from the balance schedule.
    `fracs` / `freq_pairs` / `freq_dur` override the fraction tables (the AD builder uses shorter events)."""
    fracs = fracs or FRACS
    freq_pairs = freq_pairs or FREQ_PAIRS
    target = TARGET_PARAM[group]
    base = {"trend": {"D": int(rng.integers(6, 13)), "sign": sign}, "point": {"sign": sign},
            "range_excursion": {"D": int(rng.integers(8, 17)), "sign": sign},
            "bounding": {"D": int(rng.integers(max(8, int(.6 * P)), min(P, 24) + 1))},
            "flat": {"D": int(rng.integers(8, 17)), "sign": sign}, "frequency": {}}[family]
    out = {}
    if family == "frequency":
        if target == "period":
            (ra, da), (rb, db) = choose(rng, freq_pairs)
            if max(da, db) * P > 40 or any(abs(x * P - round(x * P)) > 1e-9 for x in (ra, rb)):
                return None
            fa, fb = ra, rb
            out.update(A={"period": int(round(ra * P)), "D": int(round(da * P))}, B={"period": int(round(rb * P)), "D": int(round(db * P))})
        elif target == "duration":
            ratio, (ma, mb) = freq_dur
            if max(ma, mb) * P > 40 or abs(ratio * P - round(ratio * P)) > 1e-9 or any(abs(m * P - round(m * P)) > 1e-9 for m in (ma, mb)):
                return None
            fa, fb = ma, mb
            out.update(A={"period": int(round(ratio * P)), "D": int(round(ma * P))}, B={"period": int(round(ratio * P)), "D": int(round(mb * P))})
        else:
            fa, fb = .25, .5
            out.update(A={"period": P // 2, "D": P}, B={"period": P // 2, "D": P}, delays={"A": P // 4, "B": P // 2})
    elif target in ("rate", "magnitude", "margin", "level", "bound"):
        fa, fb = choose(rng, fracs[target])

        def value(f):
            if target == "rate":
                return q(f * S / base["D"], grid)             # reaches f * range at the last rise step
            if target == "bound":
                return q(f * S / 2, grid)                     # height between the centre line and an envelope
            return q(f * S, grid)
        out.update(A=dict(base, **{target: value(fa)}), B=dict(base, **{target: value(fb)}))
        if out["A"][target] == out["B"][target]:
            return None
    elif target == "duration":
        fa, fb = choose(rng, fracs["duration"])
        da, db = fa * P, fb * P
        if abs(da - round(da)) > 1e-9 or abs(db - round(db)) > 1e-9 or max(da, db) > 40:
            return None
        fill = {"trend": {"rate": q(rng.uniform(.03, .06) * S, grid)}, "range_excursion": {"margin": q(rng.uniform(.1, .3) * S, grid)},
                "bounding": {"bound": q(rng.uniform(-.4, .5) * S / 2, grid)}, "flat": {"level": q(rng.uniform(.15, .4) * S, grid)}}[family]
        out.update(A=dict(base, **fill, D=int(round(da))), B=dict(base, **fill, D=int(round(db))))
    else:                                                       # delay
        fa, fb = fracs["delay"][0]
        if P % 4:
            return None
        fill = {"trend": {"rate": q(rng.uniform(.03, .06) * S, grid)}, "point": {"magnitude": q(rng.uniform(.3, .6) * S, grid)},
                "range_excursion": {"margin": q(rng.uniform(.1, .3) * S, grid)}, "bounding": {"bound": q(rng.uniform(-.4, .5) * S / 2, grid)},
                "flat": {"level": q(rng.uniform(.15, .4) * S, grid)}}[family]
        out.update(A=dict(base, **fill), B=dict(base, **fill), delays={"A": int(fa * P), "B": int(fb * P)})
    if (fa < fb) != a_small:                                    # the schedule decides whether A is the smaller fraction
        out["A"], out["B"], fa, fb = out["B"], out["A"], fb, fa
        if "delays" in out:
            out["delays"] = {"A": out["delays"]["B"], "B": out["delays"]["A"]}
    out["fractions"] = {"A": fa, "B": fb}
    return out


def build_scene(cell, j, with_swap):
    group, family, side = cell
    if family == "bounding" and side is None:
        side = ("upper", "lower")[j % 2]
    sign, a_small = (1, -1)[j % 2], (j // 2) % 2 == 0
    scene_id = f"imp_{CELLS.index(cell):02d}_{j:02d}"
    base_family = BASES[(j + CELLS.index(cell)) % len(BASES)]
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(SEED, f"{scene_id}|a{attempt}")
        P = int(rng.choice(PERIODS)) if group in ("TM-DURATION", "TM-POSITION") or family == "frequency" else int(rng.integers(12, 29))
        if base_family == "harmonic":
            P = max(P, 18) if P not in PERIODS else max(P, 20)
        probe = sample_imp_base(base_family, P, 64, rng)
        S = probe["R"]
        sigma = float(rng.uniform(.02, .04) * S)
        d = decimals_for(sigma)
        grid = 10.0 ** -d
        sp = scene_params(group, family, side, S, P, grid, rng, sign, a_small)
        if sp is None:
            continue
        delays = sp.get("delays")
        tgt_ext = {k: extent(make_event(family, side, 0, sp[k])) for k in ("A", "B")}
        need = max(tgt_ext.values()) + 4 + (1 + max(delays.values()) if delays else 0)
        fitting = [w for w in IMP_GAPS if w >= need]
        if not fitting:
            continue
        W = fitting[min(len(fitting) - 1, int(rng.random() < .3))]
        lead, tail = int(np.ceil(1.5 * P)) + int(rng.integers(2, 7)), P + int(rng.integers(2, 7))
        L = int(rng.integers(max(lead + W + tail, IMP_L_MIN, 4 * W), IMP_L_MAX + 1))
        gs = int(rng.integers(lead, L - tail - W + 1))
        ge = gs + W
        targets = {}
        for k in ("A", "B"):
            if group == "TM-POSITION":
                marker = gs + 1
                targets[k] = make_event(family, side, marker + delays[k], sp[k], marker=marker, delay=delays[k])
            else:
                targets[k] = make_event(family, side, gs + int(rng.integers(2, W - max(tgt_ext.values()) - 1)), sp[k])
        if group != "TM-POSITION":
            targets["B"]["s"] = targets["A"]["s"]
        base = sample_imp_base(base_family, P, L, rng)
        base["shape"], base["R"] = probe["shape"], S
        usual, centre = render_imp(base)
        noise = rng.normal(0, sigma, L)
        ok, variants = True, {"N": {"mean": usual.copy(), "censor": [], "truth": usual + noise}}
        for k in ("A", "B"):
            ev = targets[k]
            if family == "bounding":
                f = clipped_fraction(usual, centre, ev)
                if f * ev["D"] < 1 or (1 - f) * ev["D"] < 2:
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
                raise RuntimeError((scene_id, "the target leaks outside the missing block"))
        if np.allclose(variants["A"]["truth"][gs:ge], variants["B"]["truth"][gs:ge]) or np.allclose(variants["A"]["truth"][gs:ge], variants["N"]["truth"][gs:ge]):
            continue
        break
    else:
        raise RuntimeError((scene_id, "no layout found"))
    shown = [round(float(v), d) if o else None for v, o in zip(variants["N"]["truth"], observed)]
    norm = float(np.ptp([v for v in shown if v is not None]))
    scene = {"scene_id": scene_id, "group": group, "family": family, "side": side, "targets": targets, "decimals": d, "gap": [gs, ge]}
    param = TARGET_PARAM[group]
    items = [("E", "A", "explicit"), ("R", "A", ("statistic", sp["fractions"]["A"])), ("N", "N", None)]
    if with_swap:
        items.append(("S", "B", ("statistic", sp["fractions"]["B"])))
    rows = []
    for role, variant, mode in items:
        v = variants[variant]
        if variant == "N":
            roi, context, tgt = np.ones(W, bool), NONE_CONTEXT, None
        else:
            tgt = targets[variant]
            roi = np.zeros(W, bool)
            roi[tgt["s"] - gs: tgt["s"] - gs + tgt["extent"]] = True
            context = text.imp_context_body(scene, variant, mode)
        censor = [{"s": c[0] - gs, "e": c[1] - gs, "side": c[2], "level": c[3].tolist()} for c in v["censor"] if c[0] >= gs and c[1] <= ge]
        info_mode = {"E": "explicit", "R": "relative", "S": "swapped", "N": "none"}[role]
        tags = {"transformation": "none" if role == "N" else TRANSFORMATION[param], "capability_group": "NONE" if role == "N" else group,
                "event_family": "none" if role == "N" else family, "side": side if role != "N" else None, "information_mode": info_mode,
                "statistic": STATISTIC[param] if role in ("R", "S") else None, "base_family": base_family, "base_shape": BASE_SHAPE[base_family],
                "gap_length": W, "roi_share": round(float(roi.mean()), 3),
                "direction": None if role == "N" or "sign" not in (tgt or {}) else ("up" if tgt["sign"] > 0 else "down")}
        rows.append({
            "id": f"{scene_id}_{role}", "version": VERSION, "subset": "IMP", "scene_id": scene_id, "pair_id": scene_id, "role": role,
            "tags": tags, "target_parameter": None if role == "N" else param, "reference_fraction": None if mode in (None, "explicit") else mode[1],
            "gt_variant": variant, "primary_metric": "RCRPS", "interval_convention": "half_open",
            "input": {"values": shown, "gap": [gs, ge], "decimals": d, "context": context},
            "private": {"base": base, "sigma": sigma, "target": tgt, "fractions": sp["fractions"], "roi_mask": roi.tolist(),
                        "gt_mean": v["mean"][gs:ge].tolist(), "gt_censor": censor, "truth": v["truth"][gs:ge].tolist(),
                        "usual_signal": usual.tolist(), "centre_line": centre.tolist(), "swing": S, "normalization": 1.0 / norm,
                        "full_mean": v["mean"].tolist()}})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--scenes", type=int, default=SCENES_PER_CELL)
    ap.add_argument("--swap-scenes", type=int, default=S_PER_CELL, help="scenes per cell that also get the swapped item S")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for cell in CELLS for j in range(args.scenes) for r in build_scene(cell, j, j < args.swap_scenes)]
    prompts = [{"id": r["id"], "track": "IMP", "mode": "tagged", "dataset_version": VERSION, "n": K_IMP, "temperature": 1.0, "top_p": 1.0,
                "top_k": -1, "max_tokens": 12288 + 12 * (r["input"]["gap"][1] - r["input"]["gap"][0]), "chat_template_kwargs": {"enable_thinking": False},
                "messages": text.imp_prompt_v4(r["input"]["context"], r["input"]["values"], r["input"]["gap"], r["input"]["decimals"])} for r in rows]
    files = {"subset.jsonl": rows, "inputs.jsonl": [{"id": r["id"], "tags": r["tags"], **r["input"]} for r in rows], "prompts.jsonl": prompts}
    for name, content in files.items():
        write_jsonl(args.out / name, content)
    scenes = [r for r in rows if r["role"] == "E"]
    L = [len(r["input"]["values"]) for r in scenes]
    summary = {"version": VERSION, "seed": SEED, "items": len(rows), "scenes": len(scenes), "scenes_per_cell": args.scenes, "swap_scenes_per_cell": args.swap_scenes,
               "items_by_role": dict(Counter(r["role"] for r in rows)),
               "items_by_tag": {k: dict(Counter(str(r["tags"][k]) for r in rows)) for k in ("transformation", "information_mode", "statistic", "event_family", "base_family", "base_shape", "gap_length")},
               "length_min_median_max": [min(L), float(np.median(L)), max(L)], "model_inference_performed": False}
    write_json(args.out / "summary.json", summary)
    here = Path(__file__).parent
    write_json(args.out / "manifest.json", {"version": VERSION, "artifact_sha256": {n: sha(args.out / n) for n in (*files, "summary.json")},
                                            "code_sha256": {n: sha(here / n) for n in ("build_imp_stat.py", "build_imp.py", "text.py", "events.py", "bases.py", "spec.py", "util.py")}})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
