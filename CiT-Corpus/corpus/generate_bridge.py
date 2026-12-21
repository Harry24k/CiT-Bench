"""Text-number <-> series bridge tasks (kinds 32-35).

  t2ts (32)           text numbers -> the same values as a series
  ts2t (33)           series -> comma-separated text numbers (at the row's decimals)
  ref_future (34)     target history + a reference covering the history AND the next H
                      steps, with target = a*ref + b exactly; the answer is the target
                      future, derivable ONLY through the reference
  lead_indicator (35) the reference LEADS the target by k: T[t] = a*R[t-k] + b, with
                      H <= k so the visible reference tail fully determines the future;
                      half the rows state k, half leave it to be inferred (meta.k_stated)
Representation combos for 34/35: (target_rep, ref_rep) in {num,ts}^2, exactly a quarter each
via a `(shard*shard_size + i) % 4` rotation.

Contracts:
  - numbers in text are RAW values at the row's own text precision (`codec.fmt_val`,
    `decimals(k) = 4 - k`).  `--amp-mode legacy` writes 2 zero-padded decimals instead.
  - ONE scale per row, the union over every series
  - `series_in` holds ONLY the series shown through a placeholder (PLACEHOLDER count ==
    len(series_in)); number-represented series live in the user text and in `answer_meta`
  - ts2t answers are TEXT (`series_out` is empty)

Series are synthesised (`wavelib`, plus a 30% unstructured random walk) under
`SeedSequence(ROOT_SEED, (kind, shard + shard_base, i))`; no window manifest.

Series lengths come from a length profile (`corpus.lenprof`, `--len-profile`).

Usage:
    python3 -m corpus.generate_bridge --out-dir build/json/waveform \
        [--workers 24] [--tasks ts2t ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from corpus import codec
from corpus import amp as AMP
from corpus import compose_bridge as CB
from corpus import lenprof as LP
from corpus import policy, templates as T, wavelib as WL
from corpus.text import PLACEHOLDER
from corpus.paths import ROOT

TIER = "ts_reasoning"
ROOT_SEED = 20260824
SHARD_BASE = 0
DEFAULT_JSON_DIR = ROOT / "datasets" / TIER / "v1" / "json"

KINDS = {"t2ts": 32, "ts2t": 33, "ref_future": 34, "lead_indicator": 35}
COMBOS = (("num", "ts"), ("num", "num"), ("ts", "ts"), ("ts", "num"))
# Series lengths are MODULE STATE, resolved from a length profile (`corpus.lenprof`).
# `ref_future` / `lead_indicator` are NOT in it: their lengths depend on the
# representation combo (`RF_RANGES`).  `build_shard` re-applies the profile in every worker.
LEN = LP.bands(LP.LEGACY)


def apply_len_profile(name: str) -> None:
    """Resolve one length profile into this module's `LEN` table (idempotent)."""
    global LEN
    LEN = LP.bands(name)


def _stats(series) -> dict:
    """Row `stats` block whose scale covers every series of the row."""
    return policy.row_stats(list(series))[1]


def _check(series, st) -> None:
    """Assert every series fits the row's shared scale (a violation is a builder bug)."""
    for s in series:
        z = np.asarray(s, float) / st["scale"]
        assert (np.abs(z) <= 1.0 + codec.Z_TOL).all(), "series escaped the union scale"


def _k(amp) -> int | None:
    """The scale exponent to write numbers at, or None for the 2-decimal legacy form."""
    return None if amp.mode == AMP.LEGACY else amp.k


def _round_b(b: float, amp) -> float:
    """Affine offset for `answer_meta`, kept two digits finer than the row's text."""
    return round(float(b), 4 + max(0, amp.dec - 2))


def _walk(n: int, rng) -> np.ndarray:
    # unstructured alternative to wavelib shapes: gaussian random walk, re-scaled
    # to the wavelib amplitude convention so scales match wavelib rows
    x = np.cumsum(rng.normal(0, 1, n))
    span = float(x.max() - x.min())
    if span < 1e-9:
        span = 1.0
    amp = rng.uniform(0.6, 1.2) * 100.0
    return (x - x.min()) / span * amp + rng.uniform(-40, 40)


def _series(n: int, rng) -> tuple[np.ndarray, str]:
    if rng.random() < 0.30:
        return _walk(n, rng), "walk"
    pat, nz = WL.draw_pat_noise(rng)
    return WL.synth(pat, nz, n, rng), pat


def row(task, shard, i, user, asst, s_in, s_out, st, rng, meta):
    return {"task": task, "kind": KINDS[task], "shard": shard, "i": i,
            "system": T.pick_system(rng), "user": user, "asst": asst,
            "series_in": [np.round(np.asarray(s, float), 6).tolist() for s in s_in],
            "series_out": [np.round(np.asarray(s, float), 6).tolist() for s in s_out],
            "stats": {"mean": int(st["mean"]), "scale": float(st["scale"])},
            "omit_stats": False, "style": None, "layout": "text_first",
            "answer_meta": meta}


# ---------------------------------------------------------------- builders
def build_t2ts(rng, shard, i, amp):
    n = LP.draw(rng, LEN["t2ts"])
    x, pat = _series(n, rng)
    amp.fit(x); x = amp.mul(x)
    st = _stats([x])
    amp.check(st)
    _check([x], st)
    ins = CB.instruction("t2ts", {}, rng)
    body = ["Values: " + CB.num_text(x, k=_k(amp))]
    tf = rng.random() < 0.5
    user = "\n".join([ins] + body if tf else body + [ins])
    asst = CB.prefix("t2ts", rng) + "\n" + PLACEHOLDER
    return row("t2ts", shard, i, user, asst, [], [x], st, rng,
               {"n": n, "pattern": pat}) | {"layout": "text_first" if tf else "ts_first"}


def build_ts2t(rng, shard, i, amp):
    n = LP.draw(rng, LEN["ts2t"])
    x, pat = _series(n, rng)
    amp.fit(x); x = amp.mul(x)
    st = _stats([x])
    amp.check(st)
    _check([x], st)
    ins = CB.instruction("ts2t", {}, rng)
    if amp.mode != AMP.LEGACY:
        ins = CB.with_decimals(ins, amp.dec)   # the template that promises "two decimals"
    body = [PLACEHOLDER]
    tf = rng.random() < 0.5
    user = "\n".join([ins] + body if tf else body + [ins])
    asst = CB.prefix("ts2t", rng) + "\n" + CB.num_text(x, k=_k(amp))
    vals = {"values_2dp": [round(float(v), 2) for v in x]} if amp.mode == AMP.LEGACY \
        else {"values_txt": [amp.val(v) for v in x]}
    return row("ts2t", shard, i, user, asst, [x], [], st, rng,
               {"n": n, "pattern": pat} | vals) \
        | {"layout": "text_first" if tf else "ts_first"}


def _affine(rng):
    a = float(rng.uniform(0.5, 2.0)) * (1.0 if rng.random() < 0.7 else -1.0)
    b = float(rng.uniform(-50, 50))
    return a, b


def _sections(t_rep, r_rep, hist, ref_vis, instr, layout, k=None):
    """User text with per-role blocks; PLACEHOLDER only for series-represented parts.
    layout: text_first = instruction before the data, ts_first = after."""
    data: list[str] = []
    s_in = []
    if t_rep == "ts":
        data += ["Target:", PLACEHOLDER]
        s_in.append(hist)
    else:
        data += ["Target values: " + CB.num_text(hist, k=k)]
    if r_rep == "ts":
        data += ["Reference:", PLACEHOLDER]
        s_in.append(ref_vis)
    else:
        data += ["Reference values: " + CB.num_text(ref_vis, k=k)]
    parts = [instr] + data if layout == "text_first" else data + [instr]
    return "\n".join(parts), s_in


# Length budget per representation combo: (L_lo, L_hi, H_lo, H_hi).
RF_RANGES = {"ts+ts": (16, 32, 4, 8), "num+ts": (24, 40, 6, 8),
             "ts+num": (24, 40, 6, 8), "num+num": (24, 40, 6, 8)}


def build_ref_future(rng, shard, i, combo, amp):
    t_rep, r_rep = combo
    lo, hi, hlo, hhi = RF_RANGES[f"{t_rep}+{r_rep}"]
    L = int(rng.integers(lo, hi + 1))
    H = int(rng.integers(hlo, hhi + 1))
    ref, pat = _series(L + H, rng)
    a, b = _affine(rng)
    tgt = a * ref + b
    # the affine map survives the rescale unchanged in slope; the offset is a raw quantity
    amp.fit(tgt, ref); tgt, ref = amp.mul(tgt, ref)
    st = _stats([tgt, ref])
    amp.check(st)
    _check([tgt, ref], st)
    layout = "text_first" if rng.random() < 0.5 else "ts_first"
    instr = CB.instruction("ref_future", {"h": H}, rng)
    user, s_in = _sections(t_rep, r_rep, tgt[:L], ref, instr, layout, k=_k(amp))
    asst = CB.prefix("ref_future", rng) + "\n" + PLACEHOLDER
    return row("ref_future", shard, i, user, asst, s_in, [tgt[L:]], st, rng,
               {"combo": f"{t_rep}+{r_rep}", "L": L, "H": H, "a": round(a, 4),
                "b": _round_b(b * amp.a, amp), "pattern": pat}) | {"layout": layout}


def build_lead_indicator(rng, shard, i, combo, amp):
    t_rep, r_rep = combo
    n_num = (t_rep == "num") + (r_rep == "num")
    if n_num == 0:                       # ts+ts
        k = int(rng.integers(4, 13))
        H = int(rng.integers(2, min(k, 8) + 1))
        L = int(rng.integers(k + 12, 33 + k // 2))
    else:                                # combos with numbers: L<=40, H<=8
        k = int(rng.integers(8, 13))
        H = int(rng.integers(4, min(k, 8) + 1))
        L = int(rng.integers(k + 16, 41))
    ref_ext, pat = _series(L + k, rng)          # times -k+1 .. L
    a, b = _affine(rng)
    tgt_full = a * ref_ext + b                  # tgt_full[j] pairs ref_ext[j]
    ref_vis = ref_ext[k:]                       # times 1..L  (length L)
    tgt = tgt_full[:L]                          # times 1..L: T[t] = a*R[t-k]+b
    fut = tgt_full[L:L + H]                     # = a*ref_vis[L-k : L-k+H] + b
    amp.fit(tgt, fut, ref_vis)
    tgt, fut, ref_vis = amp.mul(tgt, fut, ref_vis)
    st = _stats([tgt, fut, ref_vis])
    amp.check(st)
    _check([tgt, fut, ref_vis], st)
    k_stated = bool(rng.random() < 0.5)
    layout = "text_first" if rng.random() < 0.5 else "ts_first"
    instr = CB.instruction("lead_k" if k_stated else "lead_nok",
                           {"h": H, "k": k}, rng)
    user, s_in = _sections(t_rep, r_rep, tgt, ref_vis, instr, layout, k=_k(amp))
    asst = CB.prefix("lead_indicator", rng) + "\n" + PLACEHOLDER
    return row("lead_indicator", shard, i, user, asst, s_in, [fut], st, rng,
               {"combo": f"{t_rep}+{r_rep}", "L": L, "H": H, "k": k,
                "k_stated": k_stated, "a": round(a, 4), "b": _round_b(b * amp.a, amp),
                "pattern": pat}) | {"layout": layout}


BUILDERS = {"t2ts": build_t2ts, "ts2t": build_ts2t}
COMBO_BUILDERS = {"ref_future": build_ref_future,
                  "lead_indicator": build_lead_indicator}


def build_shard(task, shard, n, shard_size, force, shard_base, out_dir,
                amp_mode: str = AMP.LEGACY, len_profile: str = LP.LEGACY):
    apply_len_profile(len_profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{task}__{shard:05d}.jsonl"
    stat_p = out_dir / f"{task}__{shard:05d}.stats.json"
    if out_p.exists() and stat_p.exists() and not force:
        return json.loads(stat_p.read_text()) | {"cached": True}
    t0 = time.time()
    kind = KINDS[task]
    with open(out_p, "w") as f:
        for i in range(n):
            key = (kind, shard + shard_base, i)
            rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=key))
            amp = AMP.draw(amp_mode, ROOT_SEED, key)
            if task in COMBO_BUILDERS:
                combo = COMBOS[(shard * shard_size + i) % 4]
                ex = COMBO_BUILDERS[task](rng, shard, i, combo, amp)
            else:
                ex = BUILDERS[task](rng, shard, i, amp)
            f.write(json.dumps(ex) + "\n")
    st = {"tier": TIER, "task": task, "kind": kind, "shard": shard,
          "n_examples": n, "seconds": round(time.time() - t0, 1)}
    if amp_mode != AMP.LEGACY:          # non-default settings are recorded in the stats
        st["amp_mode"] = amp_mode
    if len_profile != LP.LEGACY:
        st["len_profile"] = len_profile
    stat_p.write_text(json.dumps(st, indent=2))
    return st


def main() -> None:
    ap = argparse.ArgumentParser(
        description="build the bridge ts_reasoning json shards")
    # default roster: every task except t2ts (its input carries no series)
    ap.add_argument("--tasks", nargs="*", default=sorted(set(KINDS) - {"t2ts"}))
    ap.add_argument("--n-per-task", type=int, default=100_000)
    ap.add_argument("--quota-override", type=str, default="ts2t:200000",
                    help="comma-separated task:n list overriding the default quota")
    ap.add_argument("--shard-size", type=int, default=12_500)
    ap.add_argument("--shard-base", type=int, default=SHARD_BASE)
    ap.add_argument("--out-dir", default=str(DEFAULT_JSON_DIR))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    AMP.add_cli(ap)
    LP.add_cli(ap)
    args = ap.parse_args()

    apply_len_profile(args.len_profile)

    quota = {t: args.n_per_task for t in args.tasks}
    for kv in (args.quota_override or "").split(","):
        if ":" in kv:
            t_, n_ = kv.split(":")
            if t_ in quota:
                quota[t_] = int(n_)
    jobs = []
    for task in args.tasks:
        q = quota[task]
        n_shards = (q + args.shard_size - 1) // args.shard_size
        for s in range(n_shards):
            n = min(args.shard_size, q - s * args.shard_size)
            jobs.append((task, s, n))
    print(f"{TIER}/bridge(v3): {len(args.tasks)} tasks, {len(jobs)} shards")
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_shard, t_, s_, n_, args.shard_size, args.force,
                          args.shard_base, Path(args.out_dir), args.amp_mode,
                          args.len_profile): (t_, s_)
                for (t_, s_, n_) in jobs}
        for fu in as_completed(futs):
            st = fu.result()
            done += 1
            tag = " (cached)" if st.get("cached") else ""
            print(f"  [{done}/{len(jobs)}] {st['task']}__{st['shard']:05d}: "
                  f"{st['n_examples']:,} {st['seconds']}s{tag}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
