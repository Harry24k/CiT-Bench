"""Json builder for the Chronos-based forecasting / imputation rows (kinds 0-3).

Manifest rows in, json rows out.  One manifest row becomes exactly one json row.

Variants, per manifest row (`variant_of`):
    kind 0  forecasting            manifest kind 0
    kind 1  imputation             70% of manifest kind-1 rows: uniform per-point mask,
                                   the answer is the masked values only, in position order
    kind 2  imp_gap_part           30%: one contiguous gap shown as TWO blocks
                                   (front / back, no missing points); answer = the gap
    kind 3  imp_gap_full           defined but never drawn; the id stays in `KIND_TASK`
                                   because every shard's `.stats.json` lists it.

Corruption (kinds 4/5) and constraint (kind 6) rows are NOT built here: `passes.corrupt` and
`passes.constraint` derive them from this stage's output.

Seed discipline (from the manifest row's `seed`; do not reorder these streams):
    variant branch  [seed, 3]        gap geometry [seed, 4]      mask   [seed, 2]
    date channel    [seed, 7, 4]     text         [seed, 0, 1]
The `0` in the text stream is a part index; there is one part per row.

Usage:
    python3 -m corpus.generate_fc_imp --out-dir build/json/chronos \\
        --manifest-dir build/manifests/fi_v7/train [--workers 24] [--shards N] [--peek 2]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from corpus import codec
from corpus import compose_gap as CG
from corpus import policy, templates as T
from corpus.compose_fc import (compose_fc, compose_fc_until, compose_imp,
                                    prefix_fc, prefix_imp)
from corpus.manifest import shard_path
from corpus.text import (PLACEHOLDER, fmt_stamp, index_line,
                             index_line_compressed)
from corpus.paths import ROOT

TIER = "ts_forecast_impute"
# Name of the window manifest tier (`corpus.manifest.TIERS`) the default paths point at.
MANIFEST_TIER = "fi_v7"
DEFAULT_MANIFEST_DIR = ROOT / "outputs" / "manifests" / MANIFEST_TIER / "train"
DEFAULT_JSON_DIR = ROOT / "datasets" / TIER / "v1" / "json"

GAP_P = 0.30              # of imputation rows: contiguous-gap variant instead of a mask
# Date index channel (kind 0): a window is eligible when it is short enough for the channel
# to fit; DATE_P is the rate INSIDE the eligible set, not over all rows.
DATE_P = 0.5
DATE_ELIG_LIN = 64        # eligible for the channel at all (compressed form)
DATE_LIST_MAX = 32        # enumerated form only up to this many points
# The kinds THIS generator emits.  It is written verbatim into every main shard's
# `.stats.json` (`kinds` / `kind_counts`), so a kind added by a later stage (4/5 corrupt,
# 6 constraint) must NOT be added here -- the full registry is `policy.FI_KINDS`, and the
# assert below keeps the two in step.
KIND_TASK = {0: "forecasting", 1: "imputation", 2: "imp_gap_part", 3: "imp_gap_full"}
assert all(policy.FI_KINDS[k] == v for k, v in KIND_TASK.items()), \
    "KIND_TASK disagrees with policy.FI_KINDS"


def _round6(a) -> list:
    """Raw values -> the json row's 6-decimal list (the on-disk precision of a series)."""
    return np.round(np.asarray(a, dtype=float), 6).tolist()


def _row(kind: int, system: str, user: str, asst: str, s_in, s_out, st: dict,
         layout: str, meta: dict, truncated: bool = False) -> dict:
    """One json row.  KEY ORDER IS PART OF THE FILE FORMAT -- json.dumps writes it verbatim.

    `closed`/`truncated`/`omit_stats`/`style` are fixed schema fields: `closed` is always
    True, `truncated` carries the manifest's output-truncation flag for kind 0, and the
    other two are constants."""
    return {"task": KIND_TASK[kind], "kind": kind, "system": system, "user": user,
            "asst": asst, "series_in": [_round6(s) for s in s_in],
            "series_out": [_round6(s) for s in s_out],
            "stats": {"mean": int(st["mean"]), "scale": float(st["scale"])},
            "omit_stats": False, "style": None, "layout": layout,
            "closed": True, "truncated": bool(truncated), "answer_meta": meta}


def with_row_ids(e: dict, shard_stem: str, i: int) -> dict:
    """Append the row identifiers `shard` (the output shard's stem) and `i` (its line index).

    Off by default (`build_shard(row_ids=False)`, CLI `--row-ids`).  The keys go at the END
    so every other key keeps its position (json.dumps writes insertion order, and the key
    order is part of the format)."""
    return e | {"shard": shard_stem, "i": int(i)}


# ---------------------------------------------------------------- text rendering
def render_user_asst(instruction: str, prefix: str, ts_first: bool,
                     idx_line: str | None = None) -> tuple[str, str]:
    """-> (user, assistant) text with one PLACEHOLDER per TS block.

    Layout: `ts_first` puts the block before the instruction (the wording reads back at it),
    `text_first` the other way round.  An index channel, when present, sits on the line
    directly above the block."""
    u = []
    if not ts_first:
        u.append(instruction)
    if idx_line:
        u.append(idx_line)
    u.append(PLACEHOLDER)
    if ts_first:
        u.append(instruction)
    a = [prefix, PLACEHOLDER] if prefix else [PLACEHOLDER]
    return "\n".join(u), "\n".join(a)


def fc_text(rng, n_req: int, n_in: int, date_ch: dict | None = None):
    """Forecasting turn -> (system, user, asst, layout).  Draw order (rng stream contract):
    layout coin, instruction, answer prefix, system prompt."""
    layout = "ts_first" if rng.random() < policy.TS_FIRST_P else "text_first"
    if date_ch:
        instr = compose_fc_until(rng, date_ch["end"], layout, n_in)
        idx_line = date_ch["idx_line"]
    else:
        instr = compose_fc(rng, n_req, n_in, layout)
        idx_line = None
    u, a = render_user_asst(instr, prefix_fc(rng), layout == "ts_first", idx_line)
    return T.pick_system(rng), u, a, layout


def imp_text(rng, n_points: int, holes_1based: list[int]):
    """Masked-imputation turn -> (system, user, asst, layout)."""
    layout = "ts_first" if rng.random() < policy.TS_FIRST_P else "text_first"
    use_pos = (len(holes_1based) <= policy.POS_LIST_MAX
               and rng.random() < policy.POS_LIST_P)
    instr = compose_imp(rng, n_points, holes_1based, layout, use_pos)
    u, a = render_user_asst(instr, prefix_imp(rng), layout == "ts_first")
    return T.pick_system(rng), u, a, layout


def gap_text(rng, mode: str, m: int, L: int):
    """Gap turn -> (system, user, asst, layout).  Two labelled segment blocks; the
    instruction always states the gap length m."""
    layout = "ts_first" if rng.random() < policy.TS_FIRST_P else "text_first"
    instr = CG.instruction(mode, rng, m, L)
    labA, labB = CG.labels(rng)
    blocks = "\n".join([labA, PLACEHOLDER, labB, PLACEHOLDER])
    u = "\n".join([blocks, instr]) if layout == "ts_first" else \
        "\n".join([instr, blocks])
    a = "\n".join([CG.answer_prefix(mode, rng), PLACEHOLDER])
    return T.pick_system(rng), u, a, layout


# ---------------------------------------------------------------- row builders
def fc_parts(x: np.ndarray, row: dict) -> list[dict]:
    """Manifest kind-0 row -> [one kind-0 json row].

    x: (n,) the whole source series, raw units.  The window is `x[start : start+l_in]` with
    the answer `x[start+l_in : start+l_in+l_out]`; the scale covers the INPUT only -- the
    answer is text and may exceed it.  Returns a one-element list."""
    s, li, remaining = row["start"], row["l_in"], row["l_out"]
    seed = int(row["seed"])
    x_in = x[s:s + li]
    x_rem = x[s + li:s + li + remaining]
    k, st = policy.row_stats(x_in)
    zi = codec.to_z(x_in, k)
    assert not (np.abs(zi[np.isfinite(zi)]) > 1.0 + codec.Z_TOL).any(), \
        "input escaped its scale"

    # Date index channel: drawn once per window, before the text stream.
    rd = np.random.default_rng([seed, 7, 4])
    date_ch = date_meta = None
    if li <= DATE_ELIG_LIN and rd.random() < DATE_P:
        freq, stamps = policy.draw_date_axis(rd, li + remaining)
        listed = li <= DATE_LIST_MAX and rd.random() < 0.5
        end = fmt_stamp(stamps[li + remaining - 1], freq)
        idx_line = index_line([fmt_stamp(t, freq) for t in stamps[:li]]) if listed \
            else index_line_compressed(fmt_stamp(stamps[0], freq), freq)
        date_ch = {"end": end, "idx_line": idx_line}
        date_meta = {"form": "date_listed" if listed else "date_compressed",
                     "freq": freq, "start": fmt_stamp(stamps[0], freq), "end": end}

    rng = np.random.default_rng([seed, 0, 1])
    system, user, asst, layout = fc_text(rng, remaining, li, date_ch)
    r0 = _row(0, system, user, asst, [x_in], [x_rem], st, layout,
              {"part": 0, "n_req": remaining, "l_in": int(li), "date_idx": date_meta},
              truncated=row["l_out"] < row["l_out_req"])
    r0["dual"] = bool(int(row.get("flags", 0)) & 0x20)   # manifest flag bit 5
    return [r0]


def imp_parts(x: np.ndarray, row: dict) -> list[dict]:
    """Manifest kind-1 row -> [one kind-1 json row]: uniform per-point mask.

    The masked points become NaN in `series_in[0]`; the answer is exactly the hidden
    values, oldest first."""
    s, L = row["start"], row["l_in"]
    seed = int(row["seed"])
    w = x[s:s + L]
    assert np.isfinite(w).all(), "imputation window must be gap-free"
    mrng = np.random.default_rng([seed, 2])
    for _ in range(100):
        p = mrng.uniform(policy.MASK_P_LO, policy.MASK_P_HI)
        hidden = mrng.random(L) < p
        if 0 < hidden.sum() < L:                  # at least one hidden AND one observed
            break
    else:
        raise RuntimeError("mask redraw failed")

    x_in = w.copy()
    x_in[hidden] = np.nan
    k, st = policy.row_stats(x_in)
    zi = codec.to_z(x_in, k)
    assert not (np.abs(zi[np.isfinite(zi)]) > 1.0 + codec.Z_TOL).any(), \
        "observed point escaped its scale"
    holes = (np.flatnonzero(hidden) + 1).tolist()             # 1-based positions
    rng = np.random.default_rng([seed, 0, 1])
    system, user, asst, layout = imp_text(rng, L, holes)
    return [_row(1, system, user, asst, [x_in], [w[hidden]], st, layout,
                 {"part": 0, "n_holes": len(holes)})]


def gap_parts(x: np.ndarray, row: dict, mode: str) -> list[dict]:
    """Manifest kind-1 row -> [one kind-2 json row]: contiguous gap, front/back as two
    blocks and no missing points.  `mode` is "part" (answer = the gap) or "full" (answer =
    the whole window, kind 3; never drawn by `variant_of`)."""
    s, L = row["start"], row["l_in"]
    seed = int(row["seed"])
    w = x[s:s + L]
    assert np.isfinite(w).all()
    grng = np.random.default_rng([seed, 4])
    G = int(np.clip(round(float(grng.uniform(0.15, 0.5)) * L), 2, L - 4))
    g0 = int(grng.integers(2, L - G - 2 + 1))
    front, gap, back = w[:g0], w[g0:g0 + G], w[g0 + G:]
    kind = 2 if mode == "part" else 3

    k, st = policy.row_stats(np.concatenate([front, back]))   # visible points only
    for seg in (front, back):
        assert not (np.abs(codec.to_z(seg, k)) > 1.0 + codec.Z_TOL).any(), \
            "visible segment out of range"
    ans = gap if mode == "part" else np.concatenate([front, gap, back])
    rng = np.random.default_rng([seed, 0, 1])
    system, user, asst, layout = gap_text(rng, mode, len(gap), L)
    return [_row(kind, system, user, asst, [front, back], [ans], st, layout,
                 {"part": 0, "gap_start_1based": int(len(front)) + 1,
                  "gap_len": int(len(gap))})]


def variant_of(row: dict) -> str:
    """Manifest row -> "fc" | "imp" | "gap_part" (stream [seed, 3]).  Manifest kind 1 splits
    70/30 between the mask and the contiguous-gap presentation."""
    if row.get("kind", 0) == 0:
        return "fc"
    u = float(np.random.default_rng([int(row["seed"]), 3]).random())
    return "imp" if u < 1.0 - GAP_P else "gap_part"


# ---------------------------------------------------------------- shard job
def build_shard(mf_name: str, force: bool, out_dir: Path, manifest_dir: Path,
                peek: int = 0, row_ids: bool = False) -> dict:
    """Build one manifest shard's `.jsonl` (+ `.stats.json`) into `out_dir`.

    A shard is skipped when both outputs exist and the manifest's (size, mtime) fingerprint
    still matches the one recorded in the stats file -- so a rebuilt manifest is never mixed
    with json from the previous one.  `peek > 0` prints the first rows instead of writing.

    `row_ids` (default False) appends `shard`/`i` to every row -- see `with_row_ids`."""
    import pyarrow.parquet as pq
    mf_p = Path(manifest_dir) / mf_name
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / mf_name.replace(".parquet", ".jsonl")
    stat_p = out_dir / mf_name.replace(".parquet", ".stats.json")
    mf_fp = {"mf_bytes": os.path.getsize(mf_p), "mf_mtime_ns": os.stat(mf_p).st_mtime_ns}
    if out_p.exists() and stat_p.exists() and not force and not peek:
        cached = json.loads(stat_p.read_text())
        if all(cached.get(k) == v for k, v in mf_fp.items()):
            return cached | {"cached": True}

    t0 = time.time()
    mf = pq.read_table(mf_p)
    corpus_id = int(mf.column("corpus")[0].as_py())
    shard = int(mf.column("shard")[0].as_py())
    src = pq.read_table(shard_path(corpus_id, shard), columns=["target"])
    col = src.column("target").combine_chunks()
    offs = col.offsets.to_numpy()
    vals = col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

    counts = {k: 0 for k in KIND_TASK}
    n = peeked = 0
    f = None if peek else open(out_p, "w")
    for row in mf.to_pylist():
        x = vals[offs[row["row"]]:offs[row["row"] + 1]]
        v = variant_of(row)
        if v == "fc":
            parts = fc_parts(x, row)
        elif v == "imp":
            parts = imp_parts(x, row)
        else:
            parts = gap_parts(x, row, "part" if v == "gap_part" else "full")
        if peek:
            if peeked >= peek:
                break
            for e in parts:
                print("-" * 74)
                print(f"[{e['task']} part {e['answer_meta']['part']}] "
                      f"SYSTEM: {e['system']}")
                u = e["user"]
                for sarr in e["series_in"]:
                    u = u.replace(PLACEHOLDER, f"<TS {len(sarr)}pt>", 1)
                a = e["asst"].replace(PLACEHOLDER,
                                      f"<TS {len(e['series_out'][0])}pt>")
                print("USER  :", u)
                print("ASST  :", a)
            peeked += 1
            continue
        for e in parts:
            counts[e["kind"]] += 1
            if row_ids:
                e = with_row_ids(e, out_p.stem, n)
            f.write(json.dumps(e) + "\n")
            n += 1
    if peek:
        return {"peeked": peeked}
    f.close()
    st = {"tier": TIER, "shard": mf_name.replace(".parquet", ""), "n_examples": n,
          "kinds": {str(k): KIND_TASK[k] for k in KIND_TASK},
          "kind_counts": {str(k): c for k, c in counts.items()},
          "seconds": round(time.time() - t0, 1), **mf_fp}
    if row_ids:                      # the key is written only when the flag is set
        st["row_ids"] = True
    stat_p.write_text(json.dumps(st, indent=2))
    return st


def main() -> None:
    ap = argparse.ArgumentParser(description="build the ts_forecast_impute json shards")
    ap.add_argument("--out-dir", default=str(DEFAULT_JSON_DIR))
    ap.add_argument("--manifest-dir", default=str(DEFAULT_MANIFEST_DIR))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--shards", type=int, default=0, help="build only the first N shards")
    ap.add_argument("--only", action="append", default=None,
                    help="build only manifest shards whose name contains this (repeatable)")
    ap.add_argument("--peek", type=int, default=0, help="print N rows, write nothing")
    ap.add_argument("--row-ids", action="store_true",
                    help="write the row identifiers `shard`/`i` into every json row "
                         "(off by default)")
    args = ap.parse_args()

    mdir = Path(args.manifest_dir)
    names = sorted(p.name for p in mdir.glob("*.parquet"))
    assert names, f"no manifest shards in {mdir}"
    if args.only:
        names = [n for n in names if any(o in n for o in args.only)]
        assert names, f"--only matched no shard in {mdir}"
    if args.shards:
        names = names[:args.shards]
    if args.peek:
        build_shard(names[0], True, Path(args.out_dir), mdir, peek=args.peek)
        return
    print(f"{TIER}: {len(names)} manifest shards -> {args.out_dir} "
          f"(imp split {100 * (1 - GAP_P):.0f}/{100 * GAP_P:.0f} mask/gap)", flush=True)
    t0 = time.time()
    tot: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_shard, nm, args.force, Path(args.out_dir), mdir,
                          0, args.row_ids): nm for nm in names}
        for i, fu in enumerate(as_completed(futs), 1):
            st = fu.result()
            for k, c in st.get("kind_counts", {}).items():
                tot[k] = tot.get(k, 0) + c
            print(f"  [{i}/{len(names)}] {st['shard']}: {st['n_examples']:,} "
                  f"{'cached' if st.get('cached') else str(st['seconds']) + 's'}",
                  flush=True)
    print(f"done in {time.time() - t0:.0f}s  kind_counts={tot}")


if __name__ == "__main__":
    main()
