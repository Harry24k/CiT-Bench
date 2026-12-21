#!/usr/bin/env python3
"""Instruction template library.

1.  **Satisfiability filter.**  Only templates whose placeholders are all available in the
    caller's slots are candidates, and `render()` raises on a missing key instead of
    falling back to a default sentence.

2.  **Length is always in POINTS.**  Templates never name a token count.  `length_spec.json`
    holds the ways a point budget can be stated next to a series, and
    `render_length_hint()` is the single call site.

3.  **Deterministic.**  Every draw goes through an explicit `numpy.random.Generator`.

4.  **English only.**  `LANG` is a constant and `assert_english()` rejects non-ASCII text.

5.  **Group gating.**  A file may declare `active_groups` / `unused_groups`; `pool()`
    honours it, so unused material can stay in a file without being drawn.

Files: the pools live in `instruction_templates/*.json` next to this module.

CLI::

    python3 -m corpus.templates --stats
    python3 -m corpus.templates --sample forecasting --n 5
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "instruction_templates"
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

# Which JSON file backs each task name.
FILES = {
    "forecasting": "forecasting.json",
    "imputation": "imputation.json",
    "continuation": "continuation.json",
    "captioning": "captioning.json",
    "qa": "qa.json",
    "generation": "generation.json",
    "mask_recovery": "mask_recovery.json",
    "counterfactual": "counterfactual.json",
    "_system": "system.json",
    "_length_spec": "length_spec.json",
}

# All text is English only.  Not a tunable.
LANG = "en"

# Ordering of the task families in the `--stats` listing.
PRIORITY = {
    "forecasting": 1,
    "qa": 2,
    "generation": 2,
    "continuation": 3,
    "captioning": 3,
    "mask_recovery": 3,
    "counterfactual": 3,
}


def _cache():
    if not hasattr(_cache, "d"):
        _cache.d = {}
    return _cache.d


def load(task: str) -> dict:
    c = _cache()
    if task not in c:
        c[task] = json.loads((HERE / FILES[task]).read_text(encoding="utf-8"))
    return c[task]


def placeholders(template: str) -> set[str]:
    return set(_PLACEHOLDER_RE.findall(template))


def _flatten(node, out):
    """Collect every list-of-strings under `node` keyed by its dotted path."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("task", "version", "notes", "status", "default", "default_rationale"):
                continue
            _flatten(v, out)
    elif isinstance(node, list) and node and isinstance(node[0], str):
        out.extend(node)


def layout_groups(task: str, layout: str) -> list[str]:
    """Groups whose wording fits `layout` (text_first / ts_first).  A ts_first instruction
    reads back at the data ("the series above"), so the two pools are disjoint by design."""
    return load(task).get("layouts", {}).get(layout, [])


def pool(task: str, group=None, include_unused: bool = False) -> list[str]:
    """All *active* English instruction strings for `task`.

    `group` may be a single group name or a list of them (used for layout selection).
    Groups listed in `unused_groups` are excluded unless `include_unused=True`.
    """
    d = load(task)
    node = d.get(LANG, {})
    if group is not None:
        names = [group] if isinstance(group, str) else list(group)
        out: list[str] = []
        for g in names:
            sub = node.get(g, []) if isinstance(node, dict) else []
            if isinstance(sub, list):
                out.extend(sub)
        return out
    if isinstance(node, list):
        return list(node)
    active = d.get("active_groups")
    unused = set(d.get("unused_groups", {}))
    out: list[str] = []
    for k, v in node.items():
        if not include_unused:
            if active is not None and k not in active:
                continue
            if k in unused:
                continue
        _flatten(v, out)
    return out


_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def assert_english(text: str) -> str:
    """Raises on any non-ASCII character, so non-English text and stray typographic quotes
    fail the build.
    """
    bad = _NON_ASCII.findall(text)
    if bad:
        raise ValueError(f"non-English text reached the builder: {text!r} (offending: {bad})")
    return text


def satisfiable(templates: list[str], slots: dict) -> list[str]:
    """Keep only templates whose every placeholder is present (and not None) in `slots`."""
    have = {k for k, v in slots.items() if v is not None}
    return [t for t in templates if placeholders(t) <= have]


def render(template: str, slots: dict) -> str:
    missing = placeholders(template) - {k for k, v in slots.items() if v is not None}
    if missing:
        raise KeyError(f"template {template!r} needs unset slots {sorted(missing)}")
    return template.format(**slots)


def pick_instruction(task: str, slots: dict, rng: np.random.Generator,
                     group=None, layout: str | None = None) -> str:
    """-> rendered instruction.  Raises if no template is satisfiable (never degrades silently).

    `layout` selects the group set for the two placements; `group` still overrides directly.
    """
    if group is None and layout is not None:
        group = layout_groups(task, layout) or None
    cands = satisfiable(pool(task, group), slots)
    if not cands:
        raise RuntimeError(
            f"no satisfiable {task} template for slots {sorted(slots)} layout={layout}")
    return assert_english(render(str(rng.choice(cands)), slots))


def pick_system(rng: np.random.Generator, fixed: bool = False) -> str:
    d = load("_system")
    if fixed:
        return d["eval_fixed"]
    return assert_english(str(rng.choice(d[LANG])))


def render_length_hint(n_points: int, mode: str | None = None, **extra) -> tuple[str, str]:
    """-> (user_suffix, assistant_prefix).

    The ONLY place that decides how a requested point budget is surfaced next to a series;
    the recipe is `mode`, or `default` in length_spec.json.

    `n_points` is always a POINT count.  Recipes needing more slots take them via **extra;
    a missing slot raises rather than silently emitting a broken suffix.
    """
    d = load("_length_spec")
    cand = d["candidates"][mode or d["default"]]
    slots = {"n_points": n_points, **extra}

    def fmt(s):
        if not s:
            return ""
        missing = placeholders(s) - set(slots)
        if missing:
            raise KeyError(f"length recipe {mode or d['default']!r} needs {sorted(missing)}")
        return s.format(**slots)

    return fmt(cand["user_suffix"]), fmt(cand["assistant_prefix"])


def length_decode_rule(mode: str | None = None) -> str:
    d = load("_length_spec")
    return d["candidates"][mode or d["default"]]["decode_rule"]


# --------------------------------------------------------------------------- CLI
TASKS = ["forecasting", "qa", "generation", "continuation", "captioning",
         "mask_recovery", "counterfactual"]


def _stats():
    rows, tot, tot_all = [], 0, 0
    for task in sorted(TASKS, key=lambda t: (PRIORITY[t], t)):
        n = len(pool(task))
        n_all = len(pool(task, include_unused=True))
        tot += n
        tot_all += n_all
        rows.append((task, PRIORITY[task], n, n_all - n))
    w = max(len(r[0]) for r in rows)
    print(f"{'task':<{w}}  {'prio':>4} {'active':>7} {'retired':>8}")
    for t, p, n, r in rows:
        print(f"{t:<{w}}  {p:>4} {n:>7} {r:>8}")
    for t in TASKS:
        lay = load(t).get("layouts")
        if lay:
            print(f"  {t} layouts: " + "  ".join(
                f"{k}={len(pool(t, v))}" for k, v in lay.items()))
    print(f"{'TOTAL (en)':<{w}}  {'':>4} {tot:>7} {tot_all - tot:>8}")
    print(f"\nsystem prompts: {len(load('_system')['en'])}")
    print(f"response prefixes: forecasting={len(load('forecasting')['response_prefix']['en'])} "
          f"generation={len(load('generation')['response_prefix']['en'])}")
    print(f"O10 length surface: default={load('_length_spec')['default']} "
          f"(status: {load('_length_spec')['status']})")
    # nothing non-English may be reachable
    for task in TASKS:
        for t in pool(task):
            assert_english(t)
    for t in load("_system")["en"]:
        assert_english(t)
    print("english-only gate: PASS (all reachable templates are ASCII)")


def _sample(task, n, seed):
    rng = np.random.default_rng(seed)
    slots = {"n_points": 48, "n_in": 160, "pct": 30, "rem_pct": 70,
             "domain": "electricity consumption", "granularity": "hourly",
             "channel": "HUFL", "mu": "12.3", "sigma": "4.1",
             "pattern": "linear increase", "trend": "upward", "art": "a",
             "trend_verb": "rises steadily", "opt_a": "0", "opt_b": "10"}
    # Chronos has no metadata -> show what the satisfiability filter leaves behind
    bare = {k: (None if k in ("domain", "granularity", "channel") else v)
            for k, v in slots.items()}
    for label, s in [("full-metadata", slots), ("chronos (no metadata)", bare)]:
        print(f"--- {label}")
        for _ in range(n):
            print(f"  {pick_instruction(task, s, rng)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--sample", type=str, default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.stats or not a.sample:
        _stats()
    if a.sample:
        _sample(a.sample, a.n, a.seed)
