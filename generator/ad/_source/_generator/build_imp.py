#!/usr/bin/env python3
"""Build the IMP set of Final_2027ICLR.

One scene = one base series with two reference events (A, B) in the observed part and a target
event inside the missing block. Items per scene: E (explicit value of the target parameter, value A),
R (the same parameter given as 'the same as reference A'; identical input, GT, ROI and scoring),
S (given as 'the same as reference B': identical input, different GT = the context-swapped control).
"""
import argparse
from pathlib import Path
import json
from collections import Counter

import numpy as np

import text
from bases import render_imp, sample_imp_base
from events import RECOVERY_STEPS, apply_additive, clipped_fraction, extent, q, rate_multiplier, realize, return_steps
from spec import BASES, CELLS, FREQ_COMBOS, IMP_GAPS, IMP_L_MAX, IMP_L_MIN, K_IMP, LOCATOR, OUT, SCENES_PER_CELL, SEED, TARGET_PARAM, VERSION
from util import decimals_for, rng_for, sha, write_json, write_jsonl

DATA = OUT / "imp"
MAX_ATTEMPTS = 300
TASK = ("Steps {gs}-{ge} ({W} values) are missing. Return one plausible realization including noise, rather than a "
        "noise-free average. Put all missing (index, value) pairs, one per line, inside <answer> and </answer> tags. "
        "Include no other content inside the tags.")


def freq_choices(P, target, rng):
    """(P', D) for the target pair and for the two references, honouring the whole-cycle rule."""
    combos = FREQ_COMBOS[P]
    if target == "period":
        by_d = {}
        for p2, d in combos:
            by_d.setdefault(d, []).append(p2)
        options = [(d, ps) for d, ps in by_d.items() if len(ps) >= 2 and d <= 40]
        if not options:
            return None
        d, ps = options[int(rng.integers(len(options)))]
        pa, pb = rng.choice(ps, 2, replace=False)
        return {"A": (int(pa), d), "B": (int(pb), d)}
    if target == "duration":
        by_p = {}
        for p2, d in combos:
            by_p.setdefault(p2, []).append(d)
        options = [(p2, sorted(ds)) for p2, ds in by_p.items() if len(ds) >= 2 and max(ds) <= 40]
        if not options:
            return None
        p2, ds = options[int(rng.integers(len(options)))]
        return {"A": (p2, ds[0]), "B": (p2, ds[1])}
    p2, d = combos[int(rng.integers(len([c for c in combos if c[1] <= 32])))]
    return {"A": (p2, d), "B": (p2, d)}


def make_event(family, side, s, params, marker=None, delay=None):
    ev = dict(family=family, s=int(s), **params)
    if side:
        ev["side"] = side
    if marker is not None:
        ev["marker"], ev["delay"] = int(marker), int(delay)
    if family == "trend":
        ev["m"] = RECOVERY_STEPS if ev.get("recovery") == "halving" else return_steps(ev["D"])
    ev["extent"] = extent(ev)
    return ev


def sample_scene_params(group, family, side, S, P, grid, rng, shape_quantile):
    """Return dict(A=params, B=params, refs=[paramsA, paramsB], target=name). Reference parameter dicts
    carry the family parameters only; positions are assigned by the layout."""
    target = TARGET_PARAM[group]
    sign = int(rng.choice([-1, 1]))
    out = {"target": target}

    def family_params(value=None):
        """Base family parameters with an optional override of the target parameter."""
        if family == "trend":
            p = {"rate": q(rng.uniform(.02, .05) * S, grid), "D": int(rng.integers(6, 13)), "sign": sign}
        elif family == "frequency":
            p = {"period": None, "D": None}
        elif family == "point":
            p = {"magnitude": q(rng.uniform(.25, .5) * S, grid), "sign": sign}
        elif family == "range_excursion":
            p = {"margin": q(rng.uniform(.06, .2) * S, grid), "D": int(rng.integers(8, 17)), "sign": sign}
        elif family == "bounding":                              # bound at a height between the envelopes: h in [-0.4, 0.5] of the half swing
            p = {"bound": q(rng.uniform(-.4, .5) * S / 2, grid), "D": int(rng.integers(max(8, int(.6 * P)), min(P, 24) + 1))}
        else:
            p = {"level": q(rng.uniform(.1, .3) * S, grid), "D": int(rng.integers(8, 17)), "sign": sign}
        return p

    if family == "frequency":
        fc = freq_choices(P, target, rng)
        if fc is None:
            return None
        pa, pb = {"period": fc["A"][0], "D": fc["A"][1]}, {"period": fc["B"][0], "D": fc["B"][1]}
        out.update(A=pa, B=pb, refA=dict(pa), refB=dict(pb))
        if target == "delay":
            da = int(rng.integers(1, 5))
            out.update(delays={"A": da, "B": da + int(rng.integers(3, 6))})
        return out

    base = family_params()
    if target in ("rate", "magnitude", "margin", "bound", "level"):
        key = target
        if target == "bound":                                   # two heights, at least 0.2 half-swings apart
            lo, hi = q(rng.uniform(-.4, 0) * S / 2, grid), q(rng.uniform(.2, .5) * S / 2, grid)
            va, vb = (lo, hi) if rng.random() < .5 else (hi, lo)
        else:
            small = {"rate": rng.uniform(.015, .03), "magnitude": rng.uniform(.2, .3), "margin": rng.uniform(.06, .12), "level": rng.uniform(.1, .18)}[target] * S
            va, vb = (q(small, grid), q(2 * small, grid)) if rng.random() < .5 else (q(2 * small, grid), q(small, grid))
        if va == vb:
            return None
        out.update(A=dict(base, **{key: va}), B=dict(base, **{key: vb}))
        ra, rb = family_params(), family_params()
        out.update(refA=dict(ra, **{key: va}), refB=dict(rb, **{key: vb}))
    elif target == "duration":
        da = int(rng.integers(5, 9))
        da, db = (da, 2 * da) if rng.random() < .5 else (2 * da, da)
        out.update(A=dict(base, D=da), B=dict(base, D=db), refA=dict(base, D=da), refB=dict(base, D=db))
    else:                                                        # delay
        da = int(rng.integers(1, 5))
        db = da + int(rng.integers(3, 6))
        if rng.random() < .5:
            da, db = db, da
        out.update(A=dict(base), B=dict(base), refA=family_params(), refB=family_params(), delays={"A": da, "B": db})
        if family == "frequency":
            pass
    return out


def build_scene(cell, j):
    group, family, side = cell
    if family == "bounding" and side is None:            # one side per scene outside BD-BOUND, alternating
        side = ("upper", "lower")[j % 2]
    locator = LOCATOR.get(group, "span")
    scene_id = f"imp_{CELLS.index(cell):02d}_{j:02d}"
    base_family = BASES[(j + CELLS.index(cell)) % len(BASES)]
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(SEED, f"{scene_id}|a{attempt}")
        P = int(rng.choice(sorted(FREQ_COMBOS))) if family == "frequency" else int(rng.integers(12, 29))
        if base_family == "harmonic":                      # keep the highest harmonic at >= 6 steps
            P = max(P, 18) if family != "frequency" else int(rng.choice([18, 20, 24]))
        probe = sample_imp_base(base_family, P, 64, rng)
        S = probe["R"]
        sigma = float(rng.uniform(.02, .04) * S)
        d = decimals_for(sigma)
        grid = 10.0 ** -d
        # quantile of the unit shape for bounding levels: fraction `frac` of a cycle lies beyond centre + value
        from bases import normalizer, unit_shape
        gq = np.linspace(0, 1, 4000, endpoint=False)
        us = unit_shape(base_family, gq, probe["shape"], normalizer(base_family, probe["shape"]))
        shape_quantile = lambda frac, sd: float(np.quantile(us, 1 - frac) if sd != "lower" else -np.quantile(us, frac))  # noqa: E731
        sp = sample_scene_params(group, family, side, S, P, grid, rng, shape_quantile)
        if sp is None:
            continue
        delays = sp.get("delays")
        # ---- layout: reference blocks and the missing block in random order
        ref_specs = [("A", sp["refA"]), ("B", sp["refB"])]
        if rng.random() < .5:
            ref_specs.reverse()
        ref_delay = {"A": delays["A"], "B": delays["B"]} if delays else {"A": 0, "B": 0}
        ref_ext = {k: extent(make_event(family, side, 0, p)) + (ref_delay[k] if group == "TM-POSITION" else 0) for k, p in ref_specs}
        tgt_ext = {k: extent(make_event(family, side, 0, sp[k])) for k in ("A", "B")}
        need = max(tgt_ext.values()) + 4 + (1 + max(delays.values()) if delays else 0)
        fitting = [w for w in IMP_GAPS if w >= need]
        if not fitting:
            continue
        W = fitting[min(len(fitting) - 1, int(rng.random() < .3))]
        blocks = [("ref", k, ref_ext[k]) for k, _ in ref_specs]
        blocks.insert(int(rng.integers(0, 3)), ("gap", None, W))
        gaps = [int(np.ceil(1.5 * P))] + [max(8, P // 2)] * (len(blocks) - 1) + [P]      # lead, spacings, tail (minimum)
        shortest = sum(gaps) + sum(b[2] for b in blocks)
        if shortest > IMP_L_MAX:
            continue
        L = int(rng.integers(max(shortest, IMP_L_MIN, 4 * W), IMP_L_MAX + 1))
        extra = rng.multinomial(L - shortest, np.ones(len(gaps)) / len(gaps))
        cursor = 0
        refs, gap = [], None
        for (kind, k, ext_), g, more in zip(blocks, gaps, extra):
            cursor += g + int(more)
            if kind == "gap":
                gap = [cursor, cursor + W]
            else:
                params = dict(sp["refA"] if k == "A" else sp["refB"])
                if group == "TM-POSITION":
                    refs.append(make_event(family, side, cursor + ref_delay[k], params, marker=cursor, delay=ref_delay[k]))
                else:
                    refs.append(make_event(family, side, cursor, params))
                refs[-1]["ref"] = k
            cursor += ext_
        gs, ge = gap
        targets = {}
        for k in ("A", "B"):
            if group == "TM-POSITION":
                marker = gs + 1
                targets[k] = make_event(family, side, marker + delays[k], sp[k], marker=marker, delay=delays[k])
            else:
                lead_in = int(rng.integers(2, W - max(tgt_ext.values()) - 1))
                targets[k] = make_event(family, side, gs + lead_in, sp[k])
        if group != "TM-POSITION":
            targets["B"]["s"] = targets["A"]["s"]
        # ---- trajectories
        base = sample_imp_base(base_family, P, L, rng)
        base["shape"] = probe["shape"]
        base["R"] = S
        usual, centre = render_imp(base)
        noise = rng.normal(0, sigma, L)
        ok = True
        variants = {}
        for k in ("A", "B"):
            events = refs + [targets[k]]
            if family == "bounding":                              # both clipped and unclipped steps must exist
                fr = [clipped_fraction(usual, centre, ev) for ev in events]
                if any(f * ev["D"] < 1 or (1 - f) * ev["D"] < 2 for f, ev in zip(fr, events)):
                    ok = False
                    break
            mult = rate_multiplier(L, P, events)
            track, _ = render_imp(base, mult)
            mean = track.copy()
            censor = apply_additive(mean, usual, centre, S, events)
            truth = realize(mean, censor, noise)
            variants[k] = {"mean": mean, "censor": censor, "truth": truth, "events": events}
        if not ok:
            continue
        observed = np.ones(L, bool)
        observed[gs:ge] = False
        if not np.allclose(variants["A"]["truth"][observed], variants["B"]["truth"][observed]):
            raise RuntimeError((scene_id, "the target leaks outside the missing block"))
        if np.allclose(variants["A"]["truth"][gs:ge], variants["B"]["truth"][gs:ge]):
            continue                                              # the two values must give different answers in this realization
        break
    else:
        raise RuntimeError((scene_id, "no layout found"))

    shown = [round(float(v), d) if o else None for v, o in zip(variants["A"]["truth"], observed)]
    norm = float(np.ptp([v for v in shown if v is not None]))
    scene = {"scene_id": scene_id, "cell": cell, "group": group, "family": family, "side": side, "base_family": base_family,
             "locator": locator, "refs": refs, "targets": targets, "decimals": d, "gap": [gs, ge]}
    idx = {r["ref"]: i for i, r in enumerate(refs)}
    rows = []
    for role, variant, mode in (("E", "A", "explicit"), ("R", "A", ("reference", idx["A"])), ("S", "B", ("reference", idx["B"]))):
        v = variants[variant]
        tgt = targets[variant]
        roi = np.zeros(W, bool)
        roi[tgt["s"] - gs: tgt["s"] - gs + tgt["extent"]] = True
        censor = [{"s": c[0] - gs, "e": c[1] - gs, "side": c[2], "level": c[3].tolist()} for c in v["censor"] if c[0] >= gs and c[1] <= ge]
        context = text.imp_context(scene, variant, mode)
        rows.append({
            "id": f"{scene_id}_{role}", "version": VERSION, "subset": "IMP", "scene_id": scene_id, "pair_id": scene_id, "role": role,
            "event_family": family, "side": side, "primary_capability": group, "target_parameter": TARGET_PARAM[group],
            "information_mode": "explicit" if mode == "explicit" else "reference", "reference_source": "observed_series",
            "reference_quantity_type": "latent_signal_parameter", "reference_id": None if mode == "explicit" else f"{scene_id}_ref{mode[1]}",
            "gt_variant": variant, "base_family": base_family, "locator": locator, "primary_metric": "RCRPS", "interval_convention": "half_open",
            "input": {"values": shown, "gap": [gs, ge], "decimals": d, "context": context},
            "private": {"base": base, "sigma": sigma, "refs": refs, "target": tgt, "roi_mask": roi.tolist(),
                        "gt_mean": v["mean"][gs:ge].tolist(), "gt_censor": censor, "truth": v["truth"][gs:ge].tolist(),
                        "usual_signal": usual.tolist(), "centre_line": centre.tolist(), "swing": S, "normalization": 1.0 / norm,
                        "full_mean": v["mean"].tolist()}})
    return rows


def prompt_for(row):
    gs, ge = row["input"]["gap"]
    d = row["input"]["decimals"]
    series = " ".join(f"{i}:NaN" if x is None else f"{i}:{x:.{d}f}" for i, x in enumerate(row["input"]["values"]))
    user = (row["input"]["context"] + "\n\n<series>\n" + series + "\n</series>\n\n" + TASK.format(gs=gs, ge=ge - 1, W=ge - gs))
    return [{"role": "system", "content": "You are a useful time series imputation assistant."}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--scenes", type=int, default=SCENES_PER_CELL)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for cell in CELLS for j in range(args.scenes) for r in build_scene(cell, j)]
    prompts = [{"id": r["id"], "track": "IMP", "mode": "tagged", "dataset_version": VERSION, "n": K_IMP, "temperature": 1.0, "top_p": 1.0,
                "top_k": -1, "max_tokens": 12288 + 12 * (r["input"]["gap"][1] - r["input"]["gap"][0]),
                "chat_template_kwargs": {"enable_thinking": False}, "messages": prompt_for(r)} for r in rows]
    public = [{"id": r["id"], **r["input"]} for r in rows]
    files = {"subset.jsonl": rows, "inputs.jsonl": public, "prompts.jsonl": prompts}
    for name, content in files.items():
        write_jsonl(args.out / name, content)
    scenes = [r for r in rows if r["role"] == "E"]
    L = [len(r["input"]["values"]) for r in scenes]
    summary = {"version": VERSION, "seed": SEED, "items": len(rows), "scenes": len(scenes),
               "cells": len(CELLS), "scenes_per_cell": args.scenes,
               "items_by_role": dict(Counter(r["role"] for r in rows)),
               "scenes_by_family": dict(Counter(r["event_family"] for r in scenes)),
               "scenes_by_group": dict(Counter(r["primary_capability"] for r in scenes)),
               "scenes_by_base": dict(Counter(r["base_family"] for r in scenes)),
               "gap_lengths": dict(Counter(str(r["input"]["gap"][1] - r["input"]["gap"][0]) for r in scenes)),
               "length_min_median_max": [min(L), float(np.median(L)), max(L)],
               "decimals": dict(Counter(str(r["input"]["decimals"]) for r in scenes)),
               "roi_share_of_gap_median": float(np.median([np.mean(r["private"]["roi_mask"]) for r in rows])),
               "model_inference_performed": False}
    write_json(args.out / "summary.json", summary)
    here = Path(__file__).parent
    write_json(args.out / "manifest.json", {"version": VERSION, "artifact_sha256": {n: sha(args.out / n) for n in (*files, "summary.json")},
                                            "code_sha256": {p.name: sha(here / p.name) for p in (here / "build_imp.py", here / "text.py", here / "events.py", here / "bases.py", here / "spec.py", here / "util.py")}})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    from pathlib import Path
    main()
