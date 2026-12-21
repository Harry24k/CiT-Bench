"""Arithmetic / value-readout waveform tasks (kinds 40-47).

The scale has no offset (z = x / 10**k), so raw sums, differences and constant shifts are
linear in z.  Answers are text, so an answer may leave [-1, 1] of the row's scale -- the
`oob` regime below deliberately produces such rows.

Tasks / regimes:
  40 add_c   : 80% in-range (a fifth of those in the offset regime), 20% deliberately
               out of range.
  41 sub_c   : mirror of add_c.
  42 mul     : k ~ U(0.5, 5) with |k-1| >= 0.1, stated half the time as a multiplier
               ("multiply by 2.7") and half as a percentage ("increase by 170%").  The
               answer always uses the STATED k, rounded exactly as the text rounds it.
  43 negate  : y = -x, always under the symmetric union scale.
  44 series_add / 45 series_sub : two blocks under one scale.
  46 value_readout : a value, an index or a date read off the series (raw numbers at the
               row's own text precision -- `codec.decimals(k)`, 2 under amp_mode legacy),
               over six equally-weighted question forms with an index channel.
  47 threshold_locate : first index whose value exceeds t; the stated t is re-checked so
               rounding can never move the answer.

Series are synthesised (`wavelib`) under `SeedSequence(ROOT_SEED, (kind, crc32(task) % 1000,
shard + shard_base, i))`; no window manifest.  Builders retry up to 50 times against their
own validity guard and raise rather than emitting a degenerate row.

Series lengths come from a length profile (`corpus.lenprof`, `--len-profile`).

Usage:
    python3 -m corpus.generate_arith --out-dir build/json/waveform \
        [--workers 24] [--tasks mul ...] [--peek 2]
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from corpus import codec
from corpus import amp as AMP
from corpus import compose_arith as CA2
from corpus import compose_reason as CR
from corpus import lenprof as LP
from corpus import policy, templates as T, wavelib as WL
from corpus.compose_rsn import _pick
from corpus.text import (PLACEHOLDER, fmt_stamp, index_line,
                             index_line_compressed)
from corpus.paths import ROOT

TIER = "ts_reasoning"
ROOT_SEED = 20260822
SHARD_BASE = 0
DEFAULT_JSON_DIR = ROOT / "datasets" / TIER / "v1" / "json"

KINDS = {"add_c": 40, "sub_c": 41, "mul": 42, "negate": 43,
         "series_add": 44, "series_sub": 45, "value_readout": 46,
         "threshold_locate": 47}
# Series lengths are MODULE STATE, resolved from a length profile (`corpus.lenprof`).
# `build_shard` re-applies it in every worker.
LEN = LP.bands(LP.LEGACY)


def apply_len_profile(name: str) -> None:
    """Resolve one length profile into this module's `LEN` table (idempotent)."""
    global LEN
    LEN = LP.bands(name)


OOB_P = 0.20               # add/sub deliberately-out-of-range share
OFFSET_P = 0.20            # offset-regime share where applicable
MUL_KS = [0.5, 2.0, 3.0, 4.0]


def _series(rng, offset: bool, L: int | None = None):
    pat, nz = WL.draw_pat_noise(rng)
    if L is None:
        L = LP.draw(rng, LEN["arith"])
    x = WL.synth(pat, nz, L, rng)
    if offset:
        amp = max(float(np.max(np.abs(x))), 1.0)
        x = x + float(rng.choice([-1.0, 1.0])) * amp * float(rng.uniform(12, 30))
    return x, pat, nz


def _nice_c(rng, target: float, unit: float = 1.0) -> float:
    """Round constant near `target`: a whole `unit` when the target is at least one unit,
    else the `unit/10` grid.

    `unit` is the row's own "1.0" (`Amp.unit` = 10**(k-2), and exactly 1.0 at the legacy
    k = 2).  The grid stays one order above the row's text precision (`decimals(k)`), so
    the stated constant is always exactly representable."""
    t = max(abs(target), 0.1 * unit)
    if t >= unit:
        return max(unit, float(np.floor(t / unit)) * unit)
    return max(0.1 * unit, float(np.floor(t / unit * 10)) / 10.0 * unit)


def fmt_num(v: float) -> str:
    """Dimensionless number -> text (used for the `mul` factor)."""
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _fmt_v(v: float, amp) -> str:
    """RAW value -> text.  legacy: `fmt_num`; logk: `codec.fmt_val`,
    `decimals(k) = 4 - k`."""
    return fmt_num(v) if amp.mode == AMP.LEGACY else amp.fmt(v)


def _user_single(rng, pool, slots, layout, answer_kind=None, use_dir=False,
                 idx_line=None):
    """-> the user turn for a one-block task.  An index channel, when present, sits on the
    line directly above the block."""
    text = CR.compose_user(rng, pool, slots, 1, answer_kind, use_dir, layout)
    pre = ([idx_line] if idx_line else []) + [PLACEHOLDER]
    parts = [text] + pre if layout == "text_first" else pre + [text]
    return "\n".join(parts)


# ---------------------------------------------------------------- Index channel machinery
DATE_LIST_MAX = 32          # max length of the enumerated-date form

_int_index = policy.draw_int_index      # shared with the other builders
_date_axis = policy.draw_date_axis
_fmt_stamp = fmt_stamp


_NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
             6: "six", 7: "seven", 8: "eight"}


def _off_phrase(rng, k, freq):
    """Natural-language form of a k-step offset ('2 days', 'three hours',
    '45 minutes', '1 week')."""
    if freq == "15min":
        m = 15 * k
        num, unit = (m // 60, "hour") if m % 60 == 0 else (m, "minute")
    elif freq == "hourly":
        num, unit = k, "hour"
    elif freq == "daily":
        num, unit = (k // 7, "week") if k % 7 == 0 else (k, "day")
    else:
        num, unit = k, "week"
    word = _NUM_WORD.get(num, str(num)) if rng.random() < 0.4 else str(num)
    off = f"{word} {unit}{'' if num == 1 else 's'}"
    return off, off[0].upper() + off[1:]


def _user_two(rng, pool, slots, style, layout):
    """-> the user turn for a two-block task (both blocks share the row's scale)."""
    text = CR.compose_user(rng, pool, slots, 2, layout=layout)
    blocks = "\n".join([CR.block_label(style, 1), PLACEHOLDER,
                        CR.block_label(style, 2), PLACEHOLDER])
    parts = [text, blocks] if layout == "text_first" else [blocks, text]
    return "\n".join(parts)


def _answer_rows(task, s_in, ans, st, user_fn, meta) -> list[dict]:
    """-> [one json row] whose answer is the WHOLE series `ans`, in raw units.

    `user_fn() -> (system, user, asst_prefix)`.  Always one row; `closed` and `part` are
    constant fields (True / 0)."""
    system, user, prefix = user_fn()
    return [{"task": task, "kind": KINDS[task], "system": system,
             "user": user, "asst": prefix + "\n" + PLACEHOLDER,
             "series_in": [np.round(np.asarray(s, float), 6).tolist() for s in s_in],
             "series_out": [np.round(np.asarray(ans, float), 6).tolist()],
             "stats": {"mean": int(st["mean"]), "scale": float(st["scale"])},
             "omit_stats": False, "style": meta.get("style"),
             "layout": meta["layout"], "closed": True, "truncated": False,
             "answer_meta": dict(meta, part=0)}]


# ---------------------------------------------------------------- builders
def build_addsub(rng, task, amp):
    sign = 1.0 if task == "add_c" else -1.0
    for _ in range(50):
        oob = rng.random() < OOB_P
        offset = (not oob) and rng.random() < OFFSET_P
        x, pat, nz = _series(rng, offset)
        if oob:
            amp.fit(x); x = amp.mul(x)           # the input alone sets the row's scale
            st = policy.row_stats(x)[1]          # input-only: the answer is meant to exceed it
            amp.check(st)
            zmax = float(np.max(x / st["scale"]))
            room = (1.0 - zmax) * st["scale"] if sign > 0 else \
                (1.0 + float(np.min(x / st["scale"]))) * st["scale"]
            c = _nice_c(rng, room + st["scale"] * float(rng.uniform(0.2, 0.8)), amp.unit)
        else:
            zmax = None
            c_try = float(rng.uniform(0.1, 0.8))
            x_ans_guess = x + sign * c_try * max(float(np.max(np.abs(x))), 0.1)
            amp.fit(x, x_ans_guess)              # the union the row scales by
            x, x_ans_guess = amp.mul(x, x_ans_guess)
            st = policy.row_stats([x, x_ans_guess])[1]   # union: the answer fits
            amp.check(st)
            c = _nice_c(rng, c_try * st["scale"], amp.unit)
        y = x + sign * c
        if oob:
            z = y / st["scale"]
            if not (np.abs(z) > 1.0 + codec.Z_TOL).any():
                continue                       # escape did not materialise: redraw
        else:
            z = y / st["scale"]
            if (np.abs(z) > 1.0 + codec.Z_TOL).any():
                continue
        layout = "text_first" if rng.random() < 0.5 else "ts_first"
        pool = CA2.ADD_C if task == "add_c" else CA2.SUB_C
        slots = {"c": _fmt_v(c, amp)}
        meta = {"c": c, "oob": oob, "offset": offset, "pattern": pat, "layout": layout}
        seeds = rng.integers(0, 2**31, 8)

        def user_fn(_s=seeds, _sl=slots, _lay=layout, _pool=pool):
            r2 = np.random.default_rng(_s)
            return (T.pick_system(r2),
                    _user_single(r2, _pool, dict(_sl), _lay),
                    CR.assert_english(_pick(CA2.ANS_ARITH_TS, r2)))

        rows = _answer_rows(task, [x], y, st, user_fn, meta)
        if rows:
            return rows
    raise RuntimeError(f"{task}: no valid draw in 50 tries")


def build_mul(rng, amp, k=None):
    for _ in range(50):
        # k ~ U(0.5, 5) continuous, excluding |k-1| < 0.1.
        # Phrasing is 50:50 multiplier ("multiply by 2.7") vs percent change
        # ("increase by 170%", "reduce by 20%").  The answer is ALWAYS computed from the k as
        # WRITTEN, so instruction and answer agree: the multiplier form rounds k to 2 dp, the
        # percent form rounds to an integer % and then takes k = 1 +- p/100.
        while True:
            k_raw = float(rng.uniform(0.5, 5.0))
            if abs(k_raw - 1.0) >= 0.1:
                break
        pct_form = bool(rng.random() < 0.5)
        if pct_form:
            if k_raw >= 1.0:
                pct = int(round((k_raw - 1.0) * 100)); k = 1.0 + pct / 100.0
                pct_slots = {"p": str(pct), "dir": "increase",
                             "dir_cap": "Increase", "dir_word": "upward"}
            else:
                pct = int(round((1.0 - k_raw) * 100)); k = 1.0 - pct / 100.0
                pct_slots = {"p": str(pct), "dir": "decrease",
                             "dir_cap": "Decrease", "dir_word": "downward"}
        else:
            k = float(np.round(k_raw, 2))
        offset = rng.random() < OFFSET_P
        x, pat, nz = _series(rng, offset)
        y = k * x
        if offset:
            amp.fit(x, y); x, y = amp.mul(x, y)
            st = policy.row_stats([x, y])[1]     # union: the answer fits
            amp.check(st)
            z = y / st["scale"]
            if (np.abs(z) > 1.0 + codec.Z_TOL).any():
                continue
        else:
            amp.fit(x); x = amp.mul(x); y = k * x
            st = policy.row_stats(x)[1]          # input-only: the answer may exceed it
            amp.check(st)
        layout = "text_first" if rng.random() < 0.5 else "ts_first"
        if pct_form:
            pool = CA2.MUL_PCT
            slots = dict(pct_slots)
        else:
            pool = CA2.MUL_K
            slots = {"k": fmt_num(k)}
        meta = {"k": k, "pct_form": pct_form, "offset": offset,
                "pattern": pat, "layout": layout}
        seeds = rng.integers(0, 2**31, 8)

        def user_fn(_s=seeds, _sl=slots, _lay=layout, _pool=pool):
            r2 = np.random.default_rng(_s)
            return (T.pick_system(r2),
                    _user_single(r2, _pool, dict(_sl), _lay),
                    CR.assert_english(_pick(CA2.ANS_ARITH_TS, r2)))

        rows = _answer_rows("mul", [x], y, st, user_fn, meta)
        if rows:
            return rows
    raise RuntimeError("mul: no valid draw")


def build_negate(rng, amp):
    offset = rng.random() < OFFSET_P
    x, pat, nz = _series(rng, offset)
    amp.fit(x); x = amp.mul(x)      # |y| = |x|: the symmetric union has the same peak
    y = -x
    # ALWAYS the symmetric union: the same scale as input-only (max|x| = max|y|).
    st = policy.row_stats([x, y])[1]
    amp.check(st)
    z = y / st["scale"]
    assert not (np.abs(z) > 1.0 + codec.Z_TOL).any(), "negate must fit"
    layout = "text_first" if rng.random() < 0.5 else "ts_first"
    seeds = rng.integers(0, 2**31, 8)
    meta = {"offset": offset, "pattern": pat, "layout": layout}

    def user_fn(_s=seeds, _lay=layout):
        r2 = np.random.default_rng(_s)
        return (T.pick_system(r2),
                _user_single(r2, CA2.NEGATE, {}, _lay),
                CR.assert_english(_pick(CA2.ANS_ARITH_TS, r2)))

    return _answer_rows("negate", [x], y, st, user_fn, meta)


def build_series_op(rng, task, amp):
    sub = task == "series_sub"
    for _ in range(50):
        offset = sub and rng.random() < OFFSET_P       # offset regime: series_sub only
        L = LP.draw(rng, LEN["series_op"])
        pa, na = WL.draw_pat_noise(rng)
        pb, nb = WL.draw_pat_noise(rng)
        a = WL.synth(pa, na, L, rng)
        b = WL.synth(pb, nb, L, rng)
        if offset:
            # `peak`, not `amp`: `amp` is the row's amplitude policy in this scope
            peak = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1.0)
            off = float(rng.choice([-1.0, 1.0])) * peak * float(rng.uniform(12, 30))
            a, b = a + off, b + off
        y = (a - b) if sub else (a + b)
        if offset:
            amp.fit(a, b, y); a, b, y = amp.mul(a, b, y)
            st = policy.row_stats([a, b, y])[1]  # full union: the answer fits
            amp.check(st)
            if (np.abs(y / st["scale"]) > 1.0 + codec.Z_TOL).any():
                continue
        else:
            amp.fit(a, b); a, b = amp.mul(a, b)
            y = (a - b) if sub else (a + b)
            st = policy.row_stats([a, b])[1]     # input union: the answer may exceed it
            amp.check(st)
        style = CR.draw_style(rng)
        layout = "text_first" if rng.random() < 0.5 else "ts_first"
        slots = {"A": CR.ref(style, 1), "B": CR.ref(style, 2)}
        meta = {"offset": offset, "layout": layout, "style": style}
        seeds = rng.integers(0, 2**31, 8)
        pool = CA2.SERIES_SUB if sub else CA2.SERIES_ADD

        def user_fn(_s=seeds, _sl=slots, _lay=layout, _sty=style, _p=pool):
            r2 = np.random.default_rng(_s)
            return (T.pick_system(r2),
                    _user_two(r2, _p, dict(_sl), _sty, _lay),
                    CR.assert_english(_pick(CA2.ANS_ARITH_TS, r2)))

        rows = _answer_rows(task, [a, b], y, st, user_fn, meta)
        if rows:
            return rows
    raise RuntimeError(f"{task}: no valid draw")


READOUT_SUBS = ["idx_value", "argmax_idx", "range_agg",
                "date_value", "date_offset", "date_arg"]


def _ext_draw(rng):
    ext_max = bool(rng.random() < 0.5)
    word = str(rng.choice(["maximum", "highest value", "peak value"])) if ext_max \
        else str(rng.choice(["minimum", "lowest value"]))
    return ext_max, word


def _agg_draw(rng):
    agg = str(rng.choice(["mean", "max", "min"]))
    word = str(rng.choice(["mean", "average"])) if agg == "mean" \
        else ("maximum" if agg == "max" else "minimum")
    return agg, word


def build_value_readout(rng, amp):
    """Six question forms, drawn uniformly:
    (1) direct lookup by integer index, (2) the index of the argmax/argmin, (3) aggregate over
    an index range, (4) direct lookup by date, (5) date arithmetic lookup ("two days later"),
    (6) reverse date lookup / aggregate over a date range.  Every form carries the Index
    channel: integer start 50:50 fixed/random, dates 50:50 enumerated (<=32 points) vs
    compressed."""
    sub = str(rng.choice(READOUT_SUBS))
    for _ in range(50):
        offset = rng.random() < OFFSET_P
        dated = sub.startswith("date")
        listed = bool(rng.random() < 0.5) if dated else True
        lo_, hi_ = LEN["arith"]
        L_hi = DATE_LIST_MAX if (dated and listed) else hi_
        L = int(rng.integers(lo_, L_hi + 1))
        x, pat, nz = _series(rng, offset, L)
        amp.fit(x); x = amp.mul(x)
        st = policy.row_stats(x)[1]
        amp.check(st)
        n = len(x)
        layout = "text_first" if rng.random() < 0.5 else "ts_first"
        use_dir = rng.random() < CR.DIRECTIVE_P
        ans_pool, dir_kind = CA2.ANS_VALUE, "number"
        meta = {"sub": sub, "offset": offset, "part": 0}
        if not dated:
            idx_vals, start = _int_index(rng, n)
            idx_line = index_line(idx_vals)
            meta["idx"] = {"form": "int", "start": start}
            if sub == "idx_value":
                p = int(rng.integers(0, n))
                ans_num = amp.val(x[p])
                pool, slots, ans_str = CA2.READOUT_IDX, {"P": str(idx_vals[p])}, \
                    _fmt_v(ans_num, amp)
                meta |= {"p": p, "value": ans_num}
            elif sub == "argmax_idx":
                ext_max, ext = _ext_draw(rng)
                arr = x if ext_max else -x
                if int((arr == arr.max()).sum()) != 1:
                    continue                      # tie: redraw so the answer stays unique
                p = int(np.argmax(arr))
                pool, slots, ans_str = CA2.READOUT_ARGIDX, {"ext": ext}, \
                    str(idx_vals[p])
                meta |= {"p": p, "ext": "max" if ext_max else "min"}
            else:                                 # range_agg
                w = int(rng.integers(4, min(16, n) + 1))
                a0 = int(rng.integers(0, n - w + 1))
                agg, agg_word = _agg_draw(rng)
                seg = x[a0:a0 + w]
                ans_num = amp.val({"mean": seg.mean(), "max": seg.max(),
                                   "min": seg.min()}[agg])
                pool = CA2.READOUT_RANGE
                slots = {"A": str(idx_vals[a0]), "B": str(idx_vals[a0 + w - 1]),
                         "agg": agg_word}
                ans_str = _fmt_v(ans_num, amp)
                meta |= {"a": a0, "w": w, "agg": agg, "value": ans_num}
        else:
            freq, stamps = _date_axis(rng, n)
            idx_line = index_line([_fmt_stamp(t, freq) for t in stamps]) if listed \
                else index_line_compressed(_fmt_stamp(stamps[0], freq), freq)
            meta["idx"] = {"form": "date_listed" if listed else "date_compressed",
                           "freq": freq, "start": _fmt_stamp(stamps[0], freq)}
            if sub == "date_value":
                p = int(rng.integers(0, n))
                ans_num = amp.val(x[p])
                pool, slots, ans_str = CA2.READOUT_DATE, \
                    {"D": _fmt_stamp(stamps[p], freq)}, _fmt_v(ans_num, amp)
                meta |= {"p": p, "value": ans_num}
            elif sub == "date_offset":
                k = int(rng.integers(1, 9))
                if n <= k + 1:
                    continue
                a0 = int(rng.integers(0, n - k))
                p = a0 + k
                off, off_cap = _off_phrase(rng, k, freq)
                ans_num = amp.val(x[p])
                pool = CA2.READOUT_DATEOFF
                slots = {"D": _fmt_stamp(stamps[a0], freq), "off": off,
                         "off_cap": off_cap}
                ans_str = _fmt_v(ans_num, amp)
                meta |= {"anchor": a0, "k": k, "off": off, "value": ans_num}
            elif rng.random() < 0.5:              # date_arg / reverse lookup (answer = a date)
                ext_max, ext = _ext_draw(rng)
                arr = x if ext_max else -x
                if int((arr == arr.max()).sum()) != 1:
                    continue
                p = int(np.argmax(arr))
                pool, slots = CA2.READOUT_DATEARG, {"ext": ext}
                ans_str = _fmt_stamp(stamps[p], freq)
                ans_pool, dir_kind = CA2.ANS_DATE, "date"
                meta |= {"p": p, "ext": "max" if ext_max else "min",
                         "mode": "argdate"}
            else:                                 # date_arg / aggregate over a date range
                w = int(rng.integers(4, min(16, n) + 1))
                a0 = int(rng.integers(0, n - w + 1))
                agg, agg_word = _agg_draw(rng)
                seg = x[a0:a0 + w]
                ans_num = amp.val({"mean": seg.mean(), "max": seg.max(),
                                   "min": seg.min()}[agg])
                pool = CA2.READOUT_DATERANGE
                slots = {"D1": _fmt_stamp(stamps[a0], freq),
                         "D2": _fmt_stamp(stamps[a0 + w - 1], freq),
                         "agg": agg_word}
                ans_str = _fmt_v(ans_num, amp)
                meta |= {"a": a0, "w": w, "agg": agg, "value": ans_num,
                         "mode": "daterange"}
        user = _user_single(rng, pool, slots, layout, dir_kind, use_dir,
                            idx_line=idx_line)
        asst = ans_str if use_dir else \
            CR.assert_english(_pick(ans_pool, rng).format(answer=ans_str))
        return [{"task": "value_readout", "kind": KINDS["value_readout"],
                 "system": T.pick_system(rng), "user": user, "asst": asst,
                 "series_in": [np.round(x, 6).tolist()], "series_out": [],
                 "stats": {"mean": int(st["mean"]), "scale": float(st["scale"])},
                 "omit_stats": False, "style": None, "layout": layout,
                 "closed": True, "truncated": False, "answer_meta": meta}]
    raise RuntimeError(f"value_readout[{sub}]: no valid draw")


def build_threshold_locate(rng, amp):
    for _ in range(50):
        offset = rng.random() < OFFSET_P
        x, pat, nz = _series(rng, offset, L=LP.draw(rng, LEN["threshold_locate"]))
        amp.fit(x); x = amp.mul(x)
        lo_, hi_ = float(np.min(x)), float(np.max(x))
        if hi_ - lo_ < 0.5 * amp.a:     # a raw-unit span guard, in the row's units
            continue
        t = float(rng.uniform(lo_ + 0.25 * (hi_ - lo_), hi_ - 0.1 * (hi_ - lo_)))
        above = np.nonzero(x > t)[0]
        if not len(above):
            continue
        pos = int(above[0]) + 1
        t_stated = amp.val(t)
        if not (x[pos - 1] > t_stated) or (pos > 1 and (x[:pos - 1] > t_stated).any()):
            continue                        # rounding must not move the answer
        st = policy.row_stats(x)[1]
        amp.check(st)
        # The integer Index channel is always attached.  The answer is the Index value of
        # the first crossing, which equals the 1-based position when the index starts at 1.
        idx_vals, start = _int_index(rng, len(x))
        ans_idx = idx_vals[pos - 1]
        layout = "text_first" if rng.random() < 0.5 else "ts_first"
        use_dir = rng.random() < CR.DIRECTIVE_P
        user = _user_single(rng, CA2.THRESHOLD, {"t": _fmt_v(t_stated, amp)},
                            layout, "number", use_dir,
                            idx_line=index_line(idx_vals))
        asst = str(ans_idx) if use_dir else \
            CR.assert_english(_pick(CA2.ANS_VALUE, rng).format(answer=str(ans_idx)))
        return [{"task": "threshold_locate", "kind": KINDS["threshold_locate"],
                 "system": T.pick_system(rng), "user": user, "asst": asst,
                 "series_in": [np.round(x, 6).tolist()], "series_out": [],
                 "stats": {"mean": int(st["mean"]), "scale": float(st["scale"])},
                 "omit_stats": False, "style": None, "layout": layout,
                 "closed": True, "truncated": False,
                 "answer_meta": {"t": t_stated, "pos": pos, "ans_idx": ans_idx,
                                 "idx": {"form": "int", "start": start},
                                 "offset": offset, "part": 0}}]
    raise RuntimeError("threshold_locate: no valid draw")


def gen_rows(task, rng, amp):
    if task in ("add_c", "sub_c"):
        return build_addsub(rng, task, amp)
    if task == "mul":
        return build_mul(rng, amp)
    if task == "negate":
        return build_negate(rng, amp)
    if task in ("series_add", "series_sub"):
        return build_series_op(rng, task, amp)
    if task == "value_readout":
        return build_value_readout(rng, amp)
    return build_threshold_locate(rng, amp)


TASK_QUOTA = {"add_c": 100_000, "sub_c": 100_000,
              "mul": 100_000,
              "negate": 100_000, "series_add": 100_000, "series_sub": 100_000,
              "value_readout": 100_000, "threshold_locate": 100_000}
TASK_KIND = {t: KINDS[t.split("_k")[0] if t.startswith("mul_k") else t]
             for t in TASK_QUOTA}


def build_shard(task, shard, n, force, shard_base, out_dir: Path,
                amp_mode: str = AMP.LEGACY, len_profile: str = LP.LEGACY) -> dict:
    apply_len_profile(len_profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{task}__{shard:05d}.jsonl"
    stat_p = out_dir / f"{task}__{shard:05d}.stats.json"
    if out_p.exists() and stat_p.exists() and not force:
        return json.loads(stat_p.read_text()) | {"cached": True}
    t0 = time.time()
    kind = TASK_KIND[task]
    n_rows = 0
    with open(out_p, "w") as f:
        for i in range(n):
            key = (kind, zlib.crc32(task.encode()) % 1000, shard + shard_base, i)
            rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=key))
            for r in gen_rows(task, rng, AMP.draw(amp_mode, ROOT_SEED, key)):
                r["shard"], r["i"] = shard, i
                f.write(json.dumps(r) + "\n")
                n_rows += 1
    st = {"tier": TIER, "task": task.split("_k")[0] if task.startswith("mul_k") else task,
          "kind": kind, "shard": shard, "n_base": n, "n_examples": n_rows,
          "seconds": round(time.time() - t0, 1)}
    if amp_mode != AMP.LEGACY:          # non-default settings are recorded in the stats
        st["amp_mode"] = amp_mode
    if len_profile != LP.LEGACY:
        st["len_profile"] = len_profile
    stat_p.write_text(json.dumps(st, indent=2))
    return st


def main() -> None:
    ap = argparse.ArgumentParser(
        description="build the arithmetic ts_reasoning json shards")
    ap.add_argument("--tasks", nargs="*", default=sorted(TASK_QUOTA))
    ap.add_argument("--shard-size", type=int, default=12_500)
    ap.add_argument("--shards", type=int, default=0,
                    help="build only the first N shards of each task (0 = the full quota)")
    ap.add_argument("--shard-base", type=int, default=SHARD_BASE)
    ap.add_argument("--out-dir", default=str(DEFAULT_JSON_DIR))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--peek", type=int, default=0)
    AMP.add_cli(ap)
    LP.add_cli(ap)
    args = ap.parse_args()

    apply_len_profile(args.len_profile)
    if args.peek:
        for task in args.tasks:
            print("=" * 78)
            for i in range(args.peek):
                key = (TASK_KIND[task], zlib.crc32(task.encode()) % 1000, 990_000, i)
                rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=key))
                for r in gen_rows(task, rng, AMP.draw(args.amp_mode, ROOT_SEED, key)):
                    u, a = r["user"], r["asst"]
                    for s in r["series_in"]:
                        u = u.replace(PLACEHOLDER, f"<TS {len(s)}pt>", 1)
                    for s in r["series_out"]:
                        a = a.replace(PLACEHOLDER, f"<TS {len(s)}pt>", 1)
                    print(f"[{task} p{r['answer_meta']['part']} closed={r['closed']}] "
                          f"stats={r['stats']}")
                    print("USER  :", u.replace("\n", " | ")[:230])
                    print("ASST  :", a.replace("\n", " | ")[:120])
                print("-" * 78)
        return

    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = []
    for task in args.tasks:
        quota = TASK_QUOTA[task]
        n_sh = -(-quota // args.shard_size)
        for sh in range(min(n_sh, args.shards) if args.shards else n_sh):
            jobs.append((task, sh, min(args.shard_size, quota - sh * args.shard_size)))
    print(f"{TIER}/arith: {len(args.tasks)} tasks, {len(jobs)} shards", flush=True)
    t0 = time.time()
    tot = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_shard, t_, sh, n, args.force, args.shard_base,
                          Path(args.out_dir), args.amp_mode, args.len_profile): (t_, sh)
                for t_, sh, n in jobs}
        for j, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            tot += st["n_examples"]
            print(f"  [{j}/{len(jobs)}] {st['task']}__{st['shard']:05d}: "
                  f"{st.get('n_base', 0):,} base -> {st['n_examples']:,} rows "
                  f"{'cached' if st.get('cached') else str(st['seconds']) + 's'}",
                  flush=True)
    print(f"done: {tot:,} rows in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
