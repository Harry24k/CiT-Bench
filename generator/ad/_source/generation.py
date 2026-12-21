"""Reuse the reviewed signal mechanisms and create four queries per scene."""
from collections import Counter
from copy import deepcopy
import sys

from common import ROOT, VERSION, QUOTAS, AXIS
from ad_contexts import selection_condition, context_for_ad
from ad_units import restore_original_units
from ad_bounding import redesign_bounding
from imp_conditions import prepare_imp, context_for_imp

sys.path.insert(0, str(ROOT / "_generator"))
sys.path.insert(0, str(ROOT / "_generator" / "v2"))
import text
import build_imp_v1 as imp
import build_ad_stat as ad
import build_v2 as extension
from build_imp_swaps import swapped_amplitude


def configure_imp():
    """Preserve all 12 original schedules, extend frequency to 17/17/16 gaps."""
    imp.S_SCENES = tuple(range(50))
    remaining = {24: 17, 32: 17, 48: 16}
    for j in range(12):
        remaining[imp.FREQ_GAP_OF[j]] -= 1
    for j in range(12, 50):
        harmonic = imp.BASES[(j + 1) % len(imp.BASES)] == "harmonic"
        allowed = (48,) if j % 2 and harmonic else ((32, 48) if j % 2 else (24, 32, 48))
        # Reserve the 48-step gap for later slow harmonic scenes.
        chosen = next(w for w in allowed if remaining[w] > 0)
        imp.FREQ_GAP_OF[j] = chosen
        remaining[chosen] -= 1
    assert not any(remaining.values()), remaining


def scene_rows(task, family, j):
    if task == "ad":
        rows = (extension.build_ad_scene(family, j) if family in ("amplitude", "duration")
                else ad.build_scene(next(c for c in ad.AD_CELLS if c[1] == family), j))
    elif family == "amplitude":
        rows = extension.build_imp_scene(family, j)
        rows.append(swapped_amplitude(next(r for r in rows if r["role"] == "R")))
    else:
        rows = imp.build_scene(family, j)
    return {r["role"]: r for r in rows}


def context_for(row):
    family, frac = row["requirement"], row["reference_fraction"]
    if row["task"] == "ad":
        ev = row["candidates"][row["target_idx"]]
        temporal = None
        if family == "frequency":
            temporal = text.ad_criterion_v1(ev, 2, frac)
        elif family == "duration":
            duration = f"{ev['D']} steps" if frac is None else extension.words(frac, extension.INTERVAL_WORDS)
            direction = "upward" if ev["sign"] > 0 else "downward"
            temporal = f"a segment where the whole pattern shifted {direction} for {duration}"
        return context_for_ad(row, temporal_criterion=temporal)
    return context_for_imp(row)


def expand(task, family, j, sources):
    sid = f"{task}_{family}_{j:03d}"
    oldsid = sources["E"]["scene_id"]
    reused = j < (14 if family in ("amplitude", "duration") else 12)
    rows = []
    for level in (1, 2):
        for condition in ("A", "B"):
            role = ("E" if level == 1 else "R") if condition == "A" else ("O" if task == "ad" else "S")
            row = deepcopy(sources[role])
            row.update(id=f"{sid}_L{level}_{condition}", version=VERSION, task=task,
                       scene_id=sid, pair_id=f"{sid}_L{level}", role=f"L{level}-{condition}",
                       level=level, condition=condition, axis=AXIS[family], requirement=family,
                       target_attribute=row["target_parameter"])
            row["provenance"] = {"source_scene_id": oldsid, "source_role": role,
                                 "reused_scene": reused, "generator_seed": extension.SEED if family in ("amplitude", "duration") else imp.SEED}
            if level == 1:
                frac = None
            elif task == "ad":
                frac = row["fractions"][condition]
            else:
                frac = row["private"]["fractions"][condition]
            row["reference_fraction"] = frac
            tags = row["tags"]
            tags.update(axis=AXIS[family], transformation=AXIS[family], requirement=family,
                        information_mode="explicit" if level == 1 else "reference",
                        level=level, condition=condition,
                        statistic=("interval" if family in ("frequency", "duration") else "envelope" if family in ("flat", "bounding") else "range") if level == 2 else None)
            if task == "ad":
                restore_original_units(row)
                if family == "bounding":
                    redesign_bounding(row)
                row.pop("none_event", None)
                row["fractions"].pop("none", None)
                row["is_null"] = False
                row["selection_condition"] = selection_condition(row)
                row["context"] = context_for(row)
            else:
                prepare_imp(row)
                row["input"]["context"] = context_for(row)
            rows.append(row)
    return rows


def generate():
    configure_imp()
    result = {}
    for task, quota in QUOTAS.items():
        result[task] = []
        for family, n in quota.items():
            for j in range(n):
                result[task].extend(expand(task, family, j, scene_rows(task, family, j)))
            print(f"{task}: {family} {n} scenes complete", flush=True)
    return result
