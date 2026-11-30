#!/usr/bin/env python3
"""Build the AD set of Final_2027ICLR.

One scene = one standardized series (160-256 steps, per-cycle jitter, trend, noise) holding a
declared reference event and two candidate deviations that differ in the target parameter only.
Items per scene: E (explicit value -> candidate T), R (same value given as 'the same as the
reference' -> T; identical series and answer), O (explicit value of the other candidate -> O; the
context-swapped control). Scored with the interval protocol (IoU), never with RCRPS.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import text
from bases import normalizer, render_ad, sample_ad_base, unit_shape
from build_imp import make_event, sample_scene_params
from events import apply_additive, clipped_fraction, extent, rate_multiplier, realize
from spec import AD_L_MAX, AD_L_MIN, BASES, CELLS, FREQ_COMBOS, LOCATOR, N_AD, OUT, SCENES_PER_CELL, SEED, TARGET_PARAM, TS, VERSION
from util import rng_for, sha, write_json, write_jsonl

import sys

from synth_ad import salience  # noqa: E402

DATA = OUT / "ad"
MAX_ATTEMPTS = 300
DISCORD_MIN = 1.3
STD_SHIFT_MAX = 0.25
STD_SHIFT_RANGE = 0.6            # an excursion moves the whole pattern beyond its range; three of them change the std by design
TASK = {
    "tagged": ("Report the one deviation that the context describes.\n\n"
               "Return it as a JSON object between <answer> and </answer> tags, in the form\n"
               "{\"start\": <int>, \"end\": <int>} using indices of the series (both endpoints included). "
               "Report the full interval affected by the deviation.\n"
               "If no deviation matches the description, return {\"start\": null, \"end\": null}.\n"
               "Do not include any other information inside the tags.\n\n"
               "Example:\n<answer>{\"start\": 120, \"end\": 145}</answer>"),
    "global": ("Report the one deviation that the context describes.\n"
               "Use indices of the series (both endpoints included). Report the full interval affected by the deviation. "
               "If no deviation matches the description, use {\"start\": null, \"end\": null}.\n\n"
               "Respond ONLY with the JSON object {\"start\": <int>, \"end\": <int>}. Do not explain. "
               "Output plain text only: no Markdown and no code fences."),
}


def discord_ratios(shown, P, supports):
    mp = salience.matrix_profile(np.asarray(shown, dtype=float), P)
    free = np.ones(len(mp), dtype=bool)
    for s, e in supports:
        free[max(0, s - P + 1):e + 1] = False
    floor = float(mp[free].max())
    return [float(salience.span_score(mp, s, e, P) / floor) for s, e in supports]


def displayed(ev, scale):
    """Event parameters in displayed (standardized) units, rounded to two decimals."""
    out = dict(ev)
    for key in ("rate", "magnitude", "margin", "bound", "level"):
        if key in out and out[key] is not None:
            out[key] = round(float(out[key]) / scale, 2)
    return out


def build_scene(cell, j):
    group, family, side = cell
    if family == "bounding" and side is None:
        side = ("upper", "lower")[j % 2]
    locator = LOCATOR.get(group, "span")
    scene_id = f"ad_{CELLS.index(cell):02d}_{j:02d}"
    base_family = BASES[(j + CELLS.index(cell) + 3) % len(BASES)]
    why = Counter()
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(SEED, f"{scene_id}|a{attempt}")
        P = int(rng.choice(sorted(FREQ_COMBOS))) if family == "frequency" else int(rng.integers(18, 29))
        if base_family == "harmonic" and family == "frequency":
            P = int(rng.choice([18, 20, 24]))
        base = sample_ad_base(base_family, P, AD_L_MAX, rng)
        jitter_seed = int(rng.integers(0, 2 ** 31))
        _, _, swing = render_ad(base, jitter_seed=jitter_seed)
        gq = np.linspace(0, 1, 4000, endpoint=False)
        us = unit_shape(base_family, gq, base["shape"], normalizer(base_family, base["shape"]))
        shape_quantile = lambda frac, sd: float(np.quantile(us, 1 - frac) if sd != "lower" else -np.quantile(us, frac))  # noqa: E731
        grid = 0.01 * (1 + base["noise_sigma"])
        sp = sample_scene_params(group, family, side, swing, P, grid, rng, shape_quantile)
        if sp is None:
            why["params"] += 1
            continue
        if family == "point":                                   # a one-step deviation must stand out: >= 0.45 swing
            floor = 0.45 * swing
            if sp["target"] == "magnitude":
                a, b = max(sp["A"]["magnitude"], floor), max(sp["B"]["magnitude"], floor)
                if a == b:
                    b = 2 * a
                sp["A"]["magnitude"], sp["refA"]["magnitude"], sp["B"]["magnitude"], sp["refB"]["magnitude"] = a, a, b, b
            else:
                m = max(sp["A"]["magnitude"], floor)
                for k in ("A", "B", "refA", "refB"):
                    sp[k]["magnitude"] = m
        delays = sp.get("delays")
        specs = [("ref", sp["refA"], delays["A"] if delays else 0), ("T", sp["A"], delays["A"] if delays else 0), ("O", sp["B"], delays["B"] if delays else 0)]
        order = [int(i) for i in rng.permutation(3)]
        specs = [specs[i] for i in order]
        exts = [extent(make_event(family, side, 0, p)) + (dl if group == "TM-POSITION" else 0) for _, p, dl in specs]
        gaps = [2 * P] + [int(1.5 * P)] * 2 + [int(.75 * P)]
        shortest = sum(gaps) + sum(exts)
        if shortest > AD_L_MAX:
            why["too long"] += 1
            continue
        L = int(rng.integers(max(shortest, AD_L_MIN), AD_L_MAX + 1))
        base["L"] = L
        usual, centre, swing = render_ad(base, jitter_seed=jitter_seed)
        extra = rng.multinomial(L - shortest, np.ones(4) / 4)
        cursor, events = 0, {}
        for (name, params, dl), ext_, g, more in zip(specs, exts, gaps, extra):
            cursor += g + int(more)
            if group == "TM-POSITION":
                events[name] = make_event(family, side, cursor + dl, params, marker=cursor, delay=dl)
            else:
                events[name] = make_event(family, side, cursor, params)
            cursor += ext_
        evs = [events["ref"], events["T"], events["O"]]
        if family == "bounding" and any(f * ev["D"] < 1 or (1 - f) * ev["D"] < 2 for f, ev in ((clipped_fraction(usual, centre, ev), ev) for ev in evs)):
            why["clipped fraction"] += 1
            continue
        mult = rate_multiplier(L, P, evs)
        track, _, _ = render_ad(base, mult, jitter_seed=jitter_seed)
        mean = track.copy()
        censor = apply_additive(mean, usual, centre, swing, evs)
        noise = rng.normal(0, base["noise_sigma"], L)
        x = realize(mean, censor, noise)
        clean = usual + noise
        mu, sd = float(x.mean()), float(x.std())
        if abs(sd / clean.std() - 1) > (STD_SHIFT_RANGE if family == "range_excursion" else STD_SHIFT_MAX):
            why["std shift"] += 1
            continue
        shown = np.round((x - mu) / sd, 2)
        supports = [(ev["s"], ev["s"] + ev["extent"] - 1) for ev in evs]
        ratios = discord_ratios(shown, P, supports)
        if min(ratios[1:]) < DISCORD_MIN:
            why["discord"] += 1
            continue
        break
    else:
        raise RuntimeError((scene_id, "no scene within the limits", dict(why)))

    scale = sd
    cands = [displayed(events["T"], scale), displayed(events["O"], scale)]
    ref = displayed(events["ref"], scale)
    for i, ev in enumerate(cands + [ref]):
        ev["span"] = [int(ev["s"]), int(ev["s"] + ev["extent"] - 1)]
        ev["discord_ratio"] = round(ratios[[1, 2, 0][i]], 3)
    usual_disp = (usual - mu) / sd
    lo, hi = float(usual_disp.min()), float(usual_disp.max())
    for ev in cands:
        seg = shown[ev["span"][0]:ev["span"][1] + 1]
        ev["outside_usual_range_share"] = round(float(np.mean((seg > hi) | (seg < lo))), 3)
    scene = {"scene_id": scene_id, "group": group, "family": family, "side": side, "locator": locator,
             "candidates": cands, "reference": ref, "markers": sorted(int(ev["marker"]) for ev in evs) if group == "TM-POSITION" else None}
    rows = []
    for role, target in (("E", 0), ("R", 0), ("O", 1)):
        tgt = cands[target]
        rows.append({
            "id": f"{scene_id}_{role}", "version": VERSION, "subset": "AD", "scene_id": scene_id, "pair_id": scene_id, "role": role,
            "event_family": family, "side": side, "primary_capability": group, "target_parameter": TARGET_PARAM[group],
            "information_mode": "reference" if role == "R" else "explicit", "reference_source": "observed_series",
            "reference_id": f"{scene_id}_ref" if role == "R" else None, "base_family": base_family, "locator": locator,
            "L": int(L), "P": int(P), "context": text.ad_context(scene, role), "series": [float(v) for v in shown],
            "answer": {"start": tgt["span"][0], "end": tgt["span"][1]}, "target_idx": target, "distractor_idx": [1 - target],
            "candidates": cands, "reference": ref, "markers": scene["markers"], "boundary_version": "generation-interval",
            "private": {"base": base, "jitter_seed": jitter_seed, "scale_mean": mu, "scale_std": sd, "noise_sigma_displayed": base["noise_sigma"] / sd,
                        "std_shift": float(sd / clean.std() - 1), "usual_signal_displayed": [float(v) for v in np.round(usual_disp, 4)],
                        "event_free_series": [float(v) for v in np.round((clean - mu) / sd, 4)], "attempts": attempt + 1}})
    return rows


def prompt_for(row, mode):
    series = "\n".join(", ".join(f"{i}:{row['series'][i]:.2f}" for i in range(s, min(s + 16, row["L"]))) for s in range(0, row["L"], 16))
    user = ("I have a time series anomaly detection task for you.\n\n<context>\n" + row["context"] + "\n</context>\n\n"
            "Here is the time series in index:value format:\n<series>\n" + series + "\n</series>\n\n" + TASK[mode])
    return [{"role": "system", "content": "You are a useful time series anomaly detection assistant."}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--scenes", type=int, default=SCENES_PER_CELL)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for cell in CELLS for j in range(args.scenes) for r in build_scene(cell, j)]
    prompts = [{"id": r["id"], "track": "AD", "mode": mode, "dataset_version": VERSION, "n": N_AD, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                "max_tokens": 12288 if mode == "tagged" else 2048, "chat_template_kwargs": {"enable_thinking": False}, "messages": prompt_for(r, mode)}
               for r in rows for mode in ("tagged", "global")]
    public = [{"id": r["id"], "series": r["series"], "context": r["context"]} for r in rows]
    files = {"instances.jsonl": rows, "inputs.jsonl": public, "prompts.jsonl": prompts}
    for name, content in files.items():
        write_jsonl(args.out / name, content)
    scenes = [r for r in rows if r["role"] == "E"]
    summary = {"version": VERSION, "seed": SEED, "items": len(rows), "scenes": len(scenes), "cells": len(CELLS), "scenes_per_cell": args.scenes,
               "scenes_by_family": dict(Counter(r["event_family"] for r in scenes)), "scenes_by_group": dict(Counter(r["primary_capability"] for r in scenes)),
               "scenes_by_base": dict(Counter(r["base_family"] for r in scenes)),
               "length_min_median_max": [min(r["L"] for r in scenes), float(np.median([r["L"] for r in scenes])), max(r["L"] for r in scenes)],
               "candidate_discord_min_median": [min(c["discord_ratio"] for r in scenes for c in r["candidates"]), float(np.median([c["discord_ratio"] for r in scenes for c in r["candidates"]]))],
               "candidates_partly_outside_usual_range": float(np.mean([c["outside_usual_range_share"] > 0 for r in scenes for c in r["candidates"]])),
               "target_first_in_time_share": float(np.mean([r["candidates"][0]["s"] < r["candidates"][1]["s"] for r in scenes])),
               "scene_attempts_mean_max": [float(np.mean([r["private"]["attempts"] for r in scenes])), max(r["private"]["attempts"] for r in scenes)],
               "model_inference_performed": False}
    write_json(args.out / "summary.json", summary)
    here = Path(__file__).parent
    write_json(args.out / "manifest.json", {"version": VERSION, "artifact_sha256": {n: sha(args.out / n) for n in (*files, "summary.json")},
                                            "code_sha256": {n: sha(here / n) for n in ("build_ad.py", "build_imp.py", "text.py", "events.py", "bases.py", "spec.py", "util.py")}})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
