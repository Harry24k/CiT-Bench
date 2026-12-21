"""Corruption pass (kinds 4/5): answers that deliberately ignore the true future.

Mechanism: AFTER the main forecasting/imputation json is in place, sample WITHOUT
replacement from it -- kind-0 rows for forecasting corruption, kind-2/3 rows for imputation
corruption -- and replace ONLY the instruction and the answer.  The source rows stay in the
main data.  A corruption answer is a function of the INPUT alone.

Variants (6 fc + 2 imp, `--n-per-variant` rows each; every anchor is observable in the input
or a fixed value, so the answer is always inside the row's own scale):
    fc  (x = series_in[0], H = answer_meta.n_req of the sampled row)
      hold_last      x[-1] repeated H times
      hold_min/max   min(x) / max(x) repeated
      hold_zero      0 repeated
      repeat_last    the last H points of x, cycled when len(x) < H
      shape_switch   a named waveform (sine/square/triangle) at a stated period and
                     amplitude, centred on the last observed level
    imp (front/back = series_in, G = answer_meta.gap_len)
      gap_bridge_linear   linspace(front[-1], back[0], G+2)[1:-1]
      gap_hold_edge       front[-1] repeated G times

Determinism: the sample uses `SeedSequence(ROOT_SEED, (variant_idx,))` over the sorted row
index space; per-row text uses `SeedSequence(ROOT_SEED, (1, j))`.  Both depend on the set of
main shards present, so this pass must run on a COMPLETE main build.

Usage:
    python3 -m corpus.passes.corrupt --json-dir build/json/chronos
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from corpus import codec
from corpus import compose_corrupt as CC
from corpus import policy, templates as T
from corpus.text import PLACEHOLDER
from corpus.paths import ROOT

TIER = "ts_forecast_impute"
ROOT_SEED = 20260823
DEFAULT_JSON_DIR = ROOT / "datasets" / TIER / "v1" / "json"
N_PER_VARIANT = 100_000
SHARD_SIZE = 12_500

FC_VARIANTS = ["hold_last", "hold_min", "hold_max", "hold_zero",
               "repeat_last", "shape_switch"]
IMP_VARIANTS = ["gap_bridge_linear", "gap_hold_edge"]
WAVES = ("sine", "square", "triangle")


def fc_target(variant: str, x: np.ndarray, H: int) -> np.ndarray:
    """(L,) input -> (H,) corruption answer, raw units.  `shape_switch` is not here: it
    needs the scale and its own rng (see `shape_switch_target`)."""
    if variant == "hold_last":
        return np.full(H, x[-1])
    if variant == "hold_min":
        return np.full(H, x.min())
    if variant == "hold_max":
        return np.full(H, x.max())
    if variant == "hold_zero":
        return np.zeros(H)
    if variant == "repeat_last":
        tail = x[-min(H, len(x)):]
        return np.resize(tail, H)
    raise ValueError(f"unknown fc corruption variant {variant!r}")


def imp_target(variant: str, front: np.ndarray, back: np.ndarray, G: int) -> np.ndarray:
    """front/back segments -> (G,) gap filler, raw units."""
    if variant == "gap_bridge_linear":
        return np.linspace(front[-1], back[0], G + 2)[1:-1]
    return np.full(G, front[-1])


def shape_switch_target(x: np.ndarray, H: int, scale: float, rng):
    """Waveform-switch continuation -> (y (H,), wave, period, amplitude, centre).

    In range BY CONSTRUCTION: the centre is pulled to |z| <= 0.9, so an amplitude up to
    scale*(1-|z_c|) always fits and no truncation is needed.  The amplitude is rounded to
    2 SIGNIFICANT digits, not 2 decimals, so it stays meaningful at small scales.  `.2g`
    rounds up by at most 5.9%, and 0.85 * 1.059 < 1, so the bound survives rounding."""
    wave = str(rng.choice(WAVES))
    z_c = float(np.clip(x[-1] / scale, -0.9, 0.9))
    c = z_c * scale + 0.0        # + 0.0 normalises -0.0 (the stated centre is text)
    a_max = scale * (1.0 - abs(z_c))
    amp = float(f"{float(rng.uniform(0.25, 0.85)) * a_max:.2g}")   # the value the text states
    P = int(rng.integers(8, min(32, max(8, H)) + 1))
    u = (np.arange(1, H + 1, dtype=float)) / P
    if wave == "sine":
        w = np.sin(2 * np.pi * u)
    elif wave == "square":
        w = np.sign(np.sin(2 * np.pi * u))
        w[w == 0] = 1.0
    else:                                   # triangle: starts at 0, rises first
        w = 4 * np.abs(((u + 0.75) % 1.0) - 0.5) - 1
    y = c + amp * w
    return y, wave, P, amp, round(c, 4)


def corrupt_fc(r: dict, variant: str, rng) -> dict:
    """kind-0 source row -> kind-4 row (same input block, corrupted instruction+answer)."""
    x = np.asarray(r["series_in"][0], float)
    H = int(r["answer_meta"]["n_req"])
    scale = float(r["stats"]["scale"])
    extra: dict = {}
    if variant == "shape_switch":
        y, wave, P, amp, c = shape_switch_target(x, H, scale, rng)
        extra = {"wave": wave, "period": P, "amp": amp, "center": c}
        instr = CC.fc_instruction(variant, rng, H, wave=wave, p=P, amp=amp)
    else:
        y = fc_target(variant, x, H)
        instr = CC.fc_instruction(variant, rng, H)
    layout = "ts_first" if rng.random() < policy.TS_FIRST_P else "text_first"
    u = "\n".join([instr, PLACEHOLDER]) if layout == "text_first" \
        else "\n".join([PLACEHOLDER, instr])
    a = "\n".join([CC.answer_prefix(rng), PLACEHOLDER])
    return {"task": "fc_corrupt", "kind": 4, "dual": bool(r.get("dual")),
            "system": T.pick_system(rng),
            "user": u, "asst": a, "series_in": [r["series_in"][0]],
            "series_out": [np.round(y, 6).tolist()], "stats": r["stats"],
            "omit_stats": False, "style": None, "layout": layout,
            "closed": True, "truncated": False,
            "answer_meta": {"variant": variant, "h": H, "src_task": r["task"]} | extra}


def corrupt_imp(r: dict, variant: str, rng) -> dict:
    """kind-2/3 gap row -> kind-5 row.  The answer keeps the source row's shape: gap only
    for kind 2, the whole reconstructed window for kind 3."""
    front = np.asarray(r["series_in"][0], float)
    back = np.asarray(r["series_in"][1], float)
    G = int(r["answer_meta"]["gap_len"])
    fill = imp_target(variant, front, back, G)
    full_mode = (r["kind"] == 3)
    y = np.concatenate([front, fill, back]) if full_mode else fill
    scale = float(r["stats"]["scale"])
    assert not (np.abs(y / scale) > 1.0 + codec.Z_TOL).any(), "corrupt fill escaped range"
    layout = "ts_first" if rng.random() < policy.TS_FIRST_P else "text_first"
    instr = CC.imp_instruction(variant, rng, G, full_mode)
    blocks = "\n".join(["Front segment:", PLACEHOLDER, "Back segment:", PLACEHOLDER])
    u = "\n".join([blocks, instr]) if layout == "ts_first" \
        else "\n".join([instr, blocks])
    a = "\n".join([CC.answer_prefix(rng), PLACEHOLDER])
    return {"task": "imp_corrupt", "kind": 5, "dual": False,
            "system": T.pick_system(rng),
            "user": u, "asst": a, "series_in": r["series_in"],
            "series_out": [np.round(y, 6).tolist()], "stats": r["stats"],
            "omit_stats": False, "style": None, "layout": layout,
            "closed": True, "truncated": False,
            "answer_meta": {"variant": variant, "gap_len": G, "full": full_mode,
                            "src_task": r["task"]}}


def main() -> None:
    ap = argparse.ArgumentParser(description="derive the corruption shards (kinds 4/5)")
    ap.add_argument("--json-dir", default=str(DEFAULT_JSON_DIR),
                    help="where the MAIN shards are read from")
    ap.add_argument("--out-dir", default=None,
                    help="where the corrupt_* shards are written (default: --json-dir)")
    ap.add_argument("--n-per-variant", type=int, default=N_PER_VARIANT)
    ap.add_argument("--only", action="append", default=None,
                    help="write only shards whose name contains this (repeatable). The "
                         "SAMPLE is unaffected -- the full index is always built, so a "
                         "filtered run reproduces the same rows as the full one")
    args = ap.parse_args()
    jd = Path(args.json_dir)
    od = Path(args.out_dir) if args.out_dir else jd
    od.mkdir(parents=True, exist_ok=True)

    # pass 1: index eligible rows (file, line_no) per pool, from the MAIN shards only
    t0 = time.time()
    fc_idx, gap_idx = [], []
    shards = sorted(p for p in jd.glob("*.jsonl")
                    if not p.name.startswith(("corrupt_", "constraint_")))
    assert shards, f"no main shards in {jd}"
    for sp in shards:
        with open(sp) as f:
            for ln, line in enumerate(f):
                # Eligibility: forecasting inputs MAY contain missing points, but every
                # corruption target is computed FROM the input -- max/min/last of a
                # NaN-bearing input would put NaN into an ANSWER, and answers never carry
                # missing values.  json writes NaN as the literal 'NaN', so a substring
                # test is an exact, cheap filter.  n_req >= 2 is also required.
                r = json.loads(line)
                if r["kind"] == 0:
                    if "NaN" not in line and r["answer_meta"]["n_req"] >= 2 \
                            and r["stats"]["mean"] == 0:
                        fc_idx.append((sp.name, ln))
                elif r["kind"] in (2, 3) and r["stats"]["mean"] == 0:
                    gap_idx.append((sp.name, ln))
    print(f"indexed {len(fc_idx):,} fc rows, {len(gap_idx):,} gap rows "
          f"({time.time() - t0:.0f}s)", flush=True)
    need_fc = args.n_per_variant * len(FC_VARIANTS)
    need_gap = args.n_per_variant * len(IMP_VARIANTS)
    assert len(fc_idx) >= need_fc and len(gap_idx) >= need_gap, "not enough source rows"

    # pass 2: sample WITHOUT replacement, assign variants round-robin over the sample
    picks: dict[str, list] = {}
    for _pool, idx, variants, base in (("fc", fc_idx, FC_VARIANTS, 0),
                                       ("gap", gap_idx, IMP_VARIANTS, 100)):
        rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=(base,)))
        sel = rng.choice(len(idx), size=args.n_per_variant * len(variants), replace=False)
        for j, si in enumerate(sel):
            picks.setdefault(idx[si][0], []).append(
                (idx[si][1], variants[j % len(variants)], base + j))

    # pass 3: stream shards, corrupt picked rows, write variant-sharded output
    writers: dict = {}
    counts: dict = {}
    wanted = args.only

    def emit(row):
        key = (row["kind"], row["answer_meta"]["variant"])
        counts[key] = counts.get(key, 0) + 1
        shard_no = (counts[key] - 1) // SHARD_SIZE
        wkey = (key, shard_no)
        name = f"corrupt_{row['task']}_{row['answer_meta']['variant']}__{shard_no:05d}"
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
                    ROOT_SEED, spawn_key=(1, j)))
                r = json.loads(line)
                emit(corrupt_fc(r, v, rng) if r["kind"] == 0 else corrupt_imp(r, v, rng))
                done += 1
        if done % 100_000 < SHARD_SIZE:
            print(f"  corrupted {done:,} rows...", flush=True)
    for w in writers.values():
        w.close()
    # stats.json per written shard
    for (key, shard_no) in writers:
        kind, variant = key
        task = "fc_corrupt" if kind == 4 else "imp_corrupt"
        name = f"corrupt_{task}_{variant}__{shard_no:05d}"
        n_rows = min(SHARD_SIZE, counts[key] - shard_no * SHARD_SIZE)
        (od / f"{name}.stats.json").write_text(json.dumps(
            {"tier": TIER, "task": task, "kind": kind, "variant": variant,
             "shard": shard_no, "n_examples": n_rows}, indent=2))
    print(f"done: {done:,} corruption rows "
          f"({ {f'{k[1]}': v for k, v in sorted(counts.items())} })")


if __name__ == "__main__":
    main()
