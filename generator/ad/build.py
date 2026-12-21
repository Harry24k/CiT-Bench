"""Expand each scene into two levels with paired A/B targets."""

from collections import Counter
from copy import deepcopy

from ..release import request
from . import amplitude_duration, candidates
from .bounding import redesign_bounding
from .config import AXIS, QUOTAS, SEED
from .contexts import context_for_ad, selection_condition
from .prompts import messages
from .units import restore_original_units

VERSION = "cit-bench-2027-paired-v15.1"


def expand(family, j):
    extended = family in ("amplitude", "duration")
    if extended:
        source_rows = amplitude_duration.build_ad_scene(family, j)
    else:
        cell = next(c for c in candidates.AD_CELLS if c[1] == family)
        source_rows = candidates.build_scene(cell, j)
    sources = {r["role"]: r for r in source_rows}
    task = "ad"
    sid = f"{task}_{family}_{j:03d}"
    oldsid = sources["E"]["scene_id"]
    reused = j < (14 if family in ("amplitude", "duration") else 12)
    rows = []
    for level in (1, 2):
        for condition in ("A", "B"):
            role = ("E" if level == 1 else "R") if condition == "A" else "O"
            row = deepcopy(sources[role])
            row.update(
                id=f"{sid}_L{level}_{condition}",
                version=VERSION,
                task=task,
                scene_id=sid,
                pair_id=f"{sid}_L{level}",
                role=f"L{level}-{condition}",
                level=level,
                condition=condition,
                axis=AXIS[family],
                requirement=family,
                target_attribute=row["target_parameter"],
            )
            row["provenance"] = {
                "source_scene_id": oldsid,
                "source_role": role,
                "reused_scene": reused,
                "generator_seed": amplitude_duration.SEED if extended else SEED,
            }
            row["reference_fraction"] = row["fractions"][condition] if level == 2 else None
            tags = row["tags"]
            tags.update(
                axis=AXIS[family],
                transformation=AXIS[family],
                requirement=family,
                information_mode="explicit" if level == 1 else "reference",
                level=level,
                condition=condition,
                statistic=(
                    "interval"
                    if family in ("frequency", "duration")
                    else "envelope"
                    if family in ("flat", "bounding")
                    else "range"
                )
                if level == 2
                else None,
            )
            restore_original_units(row)
            if family == "bounding":
                redesign_bounding(row)
            row["selection_condition"] = selection_condition(row)
            row["context"] = context_for_ad(row)
            rows.append(row)
    return rows


def build():
    rows = []
    for family, count in QUOTAS.items():
        for j in range(count):
            rows.extend(expand(family, j))
        print(f"AD {family}: {count} scenes generated", flush=True)
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) == 400
    assert len({r["scene_id"] for r in rows}) == 100
    cells = Counter(f"L{r['level']}/{r['axis']}" for r in rows)
    assert len(cells) == 4 and all(n == 100 for n in cells.values())
    tags, pairs, prompts = [], [], []
    meta_keys = (
        "id",
        "scene_id",
        "pair_id",
        "task",
        "axis",
        "requirement",
        "level",
        "condition",
        "target_attribute",
    )
    for row in rows:
        partner_id = row["id"][:-1] + ("B" if row["condition"] == "A" else "A")
        partner = by_id[partner_id]
        assert row["series"] == partner["series"]
        assert row["answer"] != partner["answer"]
        assert not row["is_null"]
        tags.append({**{k: row[k] for k in meta_keys}, "tags": row["tags"]})
        if row["condition"] == "A":
            pairs.append(
                {
                    "pair_id": row["pair_id"],
                    "scene_id": row["scene_id"],
                    "task": "ad",
                    "axis": row["axis"],
                    "requirement": row["requirement"],
                    "level": row["level"],
                    "ids": [row["id"], partner_id],
                }
            )
        prompts.append(request(row["id"], "ad", VERSION, messages(row, partner)))
    return {"records": rows, "prompts": prompts, "tags": tags, "pairs": pairs}
