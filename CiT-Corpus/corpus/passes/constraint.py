"""Constraint pass (kind 6): forecasting with a true and tight numeric side-condition.

Mechanism (mirrors `passes.corrupt`): AFTER the main forecasting/imputation json is in
place, sample kind-0 rows WITHOUT replacement and add ONE constraint sentence to the user
turn, before or after the original text (a coin per row).  The answer is the row's ORIGINAL
true future, unchanged.  The source rows stay in the main data.

Eligibility: kind 0, part 0, `closed` (an always-True field of the row schema), n_req >= 4.

Informativeness: a hold-last flat forecast must VIOLATE or sit far from the stated fact.
With x = input, y = true future, s = Scale:
  ub    : x[-1] - max(y) > 0.015*s     cap C = max(y) + m, m ~ U(0.01, min(0.08, gap-0.005))*s
  lb    : min(y) - x[-1] > 0.015*s     floor mirrored
  band  : x[-1] outside [min(y),max(y)] by > 0.015*s;  [lo,hi] = [min-m1, max+m2]
  peak  : |max(y) - x[-1]| > 0.05*s    stated peak = round(max(y), 2) (exact)
  shift : |mean(y) - mean(x)| > 0.05*s stated as an amount above/below the input mean
All stated numbers are RAW at 2 decimals; bounds are rounded AWAY from the truth (ceil for
an upper bound, floor for a lower one) so the 2-decimal rounding can never make the
sentence false.

Determinism: pass-2 sampling rng = `SeedSequence(ROOT_SEED, (200+vi,))`, per-row margins
rng = `SeedSequence(ROOT_SEED, (201, j))`.  A row is used by at most one variant (a used-set
across variants, fixed variant order).  Both depend on the set of main shards present, so
this pass must run on a COMPLETE main build.

Usage:
    python3 -m corpus.passes.constraint --json-dir build/json/chronos
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from corpus import compose_constraint as CN
from corpus.paths import ROOT

TIER = "ts_forecast_impute"
ROOT_SEED = 20260825
DEFAULT_JSON_DIR = ROOT / "datasets" / TIER / "v1" / "json"
N_PER_VARIANT = 100_000
SHARD_SIZE = 12_500
VARIANTS = ["ub", "lb", "band", "peak", "shift"]


def _feat(r: dict) -> dict | None:
    if r["kind"] != 0 or r["answer_meta"].get("part", 0) != 0 or not r.get("closed", False):
        return None
    if r["answer_meta"]["n_req"] < 4:
        return None
    x = np.asarray(r["series_in"][0], float)
    y = np.asarray(r["series_out"][0], float)
    x = x[np.isfinite(x)]
    if len(x) == 0 or len(y) == 0:
        return None
    s = float(r["stats"]["scale"])
    return {"last": float(x[-1]), "xmean": float(x.mean()), "ymax": float(y.max()),
            "ymin": float(y.min()), "ymean": float(y.mean()), "s": s}


def _quals(f: dict) -> set[str]:
    q = set()
    s = f["s"]
    if (f["last"] - f["ymax"]) / s > 0.015:
        q.add("ub")
    if (f["ymin"] - f["last"]) / s > 0.015:
        q.add("lb")
    if (f["last"] - f["ymax"]) / s > 0.015 or (f["ymin"] - f["last"]) / s > 0.015:
        q.add("band")
    if abs(f["ymax"] - f["last"]) / s > 0.05:
        q.add("peak")
    if abs(f["ymean"] - f["xmean"]) / s > 0.05:
        q.add("shift")
    return q


def make_row(r: dict, variant: str, rng) -> dict:
    x = np.asarray(r["series_in"][0], float)
    x = x[np.isfinite(x)]
    y = np.asarray(r["series_out"][0], float)
    s = float(r["stats"]["scale"])
    H = int(r["answer_meta"]["n_req"])
    r2 = lambda v: float(np.round(v, 2))
    # Directional rounding: round an upper bound UP and a lower bound DOWN, so that rounding
    # to 2 dp can never turn a true statement into a false one.
    ceil2 = lambda v: float(np.ceil(v * 100) / 100)
    flr2 = lambda v: float(np.floor(v * 100) / 100)
    slots = {"h": H}
    meta = {}
    if variant == "ub":
        gap = (x[-1] - y.max()) / s
        m = float(rng.uniform(0.01, max(0.011, min(0.08, gap - 0.005))))
        slots["c"] = meta["c"] = ceil2(y.max() + m * s)
        assert y.max() <= meta["c"]
    elif variant == "lb":
        gap = (y.min() - x[-1]) / s
        m = float(rng.uniform(0.01, max(0.011, min(0.08, gap - 0.005))))
        slots["c"] = meta["c"] = flr2(y.min() - m * s)
        assert y.min() >= meta["c"]
    elif variant == "band":
        up_gap = (x[-1] - y.max()) / s
        lo_gap = (y.min() - x[-1]) / s
        m_hi = float(rng.uniform(0.01, max(0.011, min(0.08, up_gap - 0.005))
                                 if up_gap > 0.015 else 0.08))
        m_lo = float(rng.uniform(0.01, max(0.011, min(0.08, lo_gap - 0.005))
                                 if lo_gap > 0.015 else 0.08))
        slots["lo"] = meta["lo"] = flr2(y.min() - m_lo * s)
        slots["hi"] = meta["hi"] = ceil2(y.max() + m_hi * s)
        assert meta["lo"] <= y.min() and y.max() <= meta["hi"]
    elif variant == "peak":
        slots["v"] = meta["v"] = r2(y.max())
    else:                                    # shift
        d = y.mean() - x.mean()
        slots["d"] = meta["d"] = r2(abs(d))
        slots["dir"] = meta["dir"] = "above" if d >= 0 else "below"
    line = CN.constraint_line(variant, rng, slots)
    return {"task": "fc_constraint", "kind": 6, "system": r["system"],
            "dual": bool(r.get("dual")),
            "user": (line + "\n" + r["user"] if rng.random() < 0.5
                     else r["user"] + "\n" + line), "asst": r["asst"],
            "series_in": r["series_in"], "series_out": r["series_out"],
            "stats": r["stats"], "omit_stats": r.get("omit_stats", False),
            "style": r.get("style"), "layout": r.get("layout"),
            "closed": True, "truncated": False,
            "answer_meta": {"variant": variant, "h": H,
                            "src_task": r["task"]} | meta}


def main() -> None:
    ap = argparse.ArgumentParser(description="derive the constraint shards (kind 6)")
    ap.add_argument("--json-dir", default=str(DEFAULT_JSON_DIR),
                    help="where the MAIN shards are read from")
    ap.add_argument("--out-dir", default=None,
                    help="where the constraint_* shards are written (default: --json-dir)")
    ap.add_argument("--n-per-variant", type=int, default=N_PER_VARIANT)
    ap.add_argument("--only", action="append", default=None,
                    help="write only shards whose name contains this (repeatable). The "
                         "SAMPLE is unaffected -- the full index is always built, so a "
                         "filtered run reproduces the same rows as the full one")
    args = ap.parse_args()
    jd = Path(args.json_dir)
    od = Path(args.out_dir) if args.out_dir else jd
    od.mkdir(parents=True, exist_ok=True)

    # pass 1: qualification index over MAIN shards only
    t0 = time.time()
    idx = {v: [] for v in VARIANTS}          # variant -> [(file, ln)]
    shards = sorted(p for p in jd.glob("*.jsonl")
                    if not p.name.startswith(("corrupt_", "constraint_")))
    assert shards, f"no main shards in {jd}"
    for sp in shards:
        with open(sp) as f:
            for ln, line in enumerate(f):
                r = json.loads(line)
                ft = _feat(r)
                if ft is None:
                    continue
                for v in _quals(ft):
                    idx[v].append((sp.name, ln))
    print("qualifying rows:", {v: f"{len(k):,}" for v, k in idx.items()},
          f"({time.time()-t0:.0f}s)", flush=True)

    # pass 2: per-variant sample without replacement across variants
    used = set()
    picks = {}                               # file -> [(ln, variant, j)]
    j_global = 0
    for vi, v in enumerate(VARIANTS):
        pool = [t for t in idx[v] if t not in used]
        assert len(pool) >= args.n_per_variant, \
            f"{v}: {len(pool):,} qualifying < {args.n_per_variant:,}"
        rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED,
                                                           spawn_key=(200 + vi,)))
        sel = rng.choice(len(pool), size=args.n_per_variant, replace=False)
        for si in sel:
            t = pool[si]
            used.add(t)
            picks.setdefault(t[0], []).append((t[1], v, j_global))
            j_global += 1
    # pass 3: stream and write
    writers, counts = {}, {}
    wanted = args.only

    def emit(row):
        key = row["answer_meta"]["variant"]
        counts[key] = counts.get(key, 0) + 1
        shard_no = (counts[key] - 1) // SHARD_SIZE
        wkey = (key, shard_no)
        name = f"constraint_fc_{key}__{shard_no:05d}"
        if wanted and not any(o in name for o in wanted):
            return
        if wkey not in writers:
            writers[wkey] = open(od / f"{name}.jsonl", "w")
        writers[wkey].write(json.dumps(row) + "\n")

    done = 0
    for sp in shards:
        want = {ln: (v, j) for ln, v, j in picks.get(sp.name, [])}
        if not want:
            continue
        with open(sp) as f:
            for ln, line in enumerate(f):
                if ln not in want:
                    continue
                v, j = want[ln]
                rng = np.random.default_rng(np.random.SeedSequence(
                    ROOT_SEED, spawn_key=(201, j)))
                emit(make_row(json.loads(line), v, rng))
                done += 1
        if done % 100_000 < SHARD_SIZE:
            print(f"  constrained {done:,} rows...", flush=True)
    for w in writers.values():
        w.close()
    for (key, shard_no) in writers:
        name = f"constraint_fc_{key}__{shard_no:05d}"
        n_rows = min(SHARD_SIZE, counts[key] - shard_no * SHARD_SIZE)
        (od / f"{name}.stats.json").write_text(json.dumps(
            {"tier": TIER, "task": "fc_constraint", "kind": 6, "variant": key,
             "shard": shard_no, "n_examples": n_rows}, indent=2))
    print(f"done: {done:,} constraint rows ({counts})")


if __name__ == "__main__":
    main()
