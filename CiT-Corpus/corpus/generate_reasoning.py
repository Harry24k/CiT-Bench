"""Multi-series waveform tasks (kinds 21-27): concat, positional copy, split, lead/lag,
subsequence location, continuation matching and multi-series QA.

Series are synthesised from `corpus.wavelib` under
`SeedSequence(ROOT_SEED, (kind, shard + shard_base, i))`; no window manifest.

json row:
  task, kind, shard, i, system, user, asst      (user/asst carry one PLACEHOLDER per block)
  series_in [[...]], series_out [[...]]         (raw values, block order)
  stats {mean, scale}, omit_stats, style, layout, answer_meta

Correctness rules enforced here:
  - ONE scale for the whole row: the union over EVERY series, with a strict |z| <= 1 assert
    on every block.  Under `--amp-mode logk` the row is peak-normalised to that same union
    and multiplied by one amplitude (`corpus.amp`), so every block of a row keeps its
    relative size.  The rescale happens BEFORE the z-space uniqueness checks (their
    0.02 margin is about the FINAL block) and AFTER the raw-unit margin checks of multi_qa
    (whose thresholds are written in the waveform library's own units).
  - answer position/label uniform (per-example draw), label style synchronised
  - lead_lag / locate_subseq: alignment uniqueness VERIFIED numerically (redraw if a wrong
    shift/position matches within margin)
  - multi_qa: the target property must hold with a numeric margin (redraw otherwise)

`omit_stats` is a row field without effect on the text.  Its coin is still drawn because it
is part of the rng stream.

Series lengths come from a length profile (`corpus.lenprof`, `--len-profile`).

Usage:
    python3 -m corpus.generate_reasoning --out-dir build/json/waveform \
        [--workers 24] [--tasks split ...] [--peek 2]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from corpus import codec
from corpus import amp as AMP
from corpus import compose_reason as CR
from corpus import lenprof as LP
from corpus import policy, templates as T, wavelib as WL
from corpus.text import PLACEHOLDER, index_line
from corpus.paths import ROOT

TIER = "ts_reasoning"
ROOT_SEED = 20260821
SHARD_BASE = 0            # offset added to the shard index in every row's seed key
DEFAULT_JSON_DIR = ROOT / "datasets" / TIER / "v1" / "json"

KINDS = {"concat": 21, "positional_copy": 22, "split": 23, "lead_lag": 24,
         "locate_subseq": 25, "continuation_match": 26, "multi_qa": 27}
# Series lengths are MODULE STATE, resolved from a length profile (`corpus.lenprof`).
# `build_shard` re-applies it in every worker.
LEN = LP.bands(LP.LEGACY)


def apply_len_profile(name: str) -> None:
    """Resolve one length profile into this module's `LEN` table (idempotent)."""
    global LEN
    LEN = LP.bands(name)


GEN_FRACTION = 0.30       # continuation_match / multi_qa: answer-is-a-block share
OMIT_STATS_P = 0.5        # probability of the `omit_stats` row field (see the module docstring)


# ---------------------------------------------------------------- shared helpers
def z_of(x: np.ndarray, st: dict) -> np.ndarray:
    """(L,) raw values -> (L,) grid units under the row's scale (z = x / 10**k)."""
    return np.asarray(x, dtype=np.float64) / st["scale"]


def union_stats(series: list[np.ndarray]) -> dict:
    """Row `stats` block whose scale covers EVERY series of the row."""
    return policy.row_stats(list(series))[1]


def check_bounds(series: list[np.ndarray], st: dict) -> None:
    """Assert every block fits the row's shared scale (a violation is a builder bug)."""
    for s in series:
        assert (np.abs(z_of(s, st)) <= 1.0 + codec.Z_TOL).all(), \
            "series escaped the union scale"


def blocks_section(style: str, n: int) -> str:
    return "\n".join(f"{CR.block_label(style, i + 1)}\n{PLACEHOLDER}" for i in range(n))


def draw_layout(rng) -> str:
    return "text_first" if rng.random() < 0.5 else "ts_first"


def assemble_user(text: str, style: str, n_blocks: int, layout: str,
                  idx_line: str | None = None) -> str:
    """-> the user turn.  `layout` is drawn BEFORE the text is composed (an opener says
    "below" or "above").  An index channel sits directly above the blocks and labels the
    FIRST block 1:1; multi-block tasks say so in the instruction."""
    pre = [idx_line] if idx_line else []
    blocks = blocks_section(style, n_blocks)
    if layout == "text_first":
        parts = [text] + pre + [blocks]
    else:
        parts = pre + [blocks, text]
    return "\n".join(parts)


def label_answer(rng, style: str, idx: int, use_directive: bool) -> str:
    """Bare label when a 'label only' directive was issued; otherwise any frame."""
    tok = CR.answer_token(style, idx)
    if use_directive:
        return tok
    if rng.random() < 0.5:
        return CR.answer(rng, CR.ANS_LABEL, {"answer": tok})
    return CR.answer(rng, CR.ANS_LABEL_SENT, {"Ref": CR.ref(style, idx)})


def number_answer(rng, value: int, use_directive: bool, sent_tpl: str | None = None) -> str:
    if use_directive:
        return str(value)
    if sent_tpl is not None and rng.random() < 0.4:
        return CR.assert_english(sent_tpl)
    return CR.answer(rng, CR.ANS_NUMBER, {"answer": str(value)})


def rnd_len(rng, band=None, parity=None) -> int:
    """One block length ~ U{band} (default `LEN["default"]`), redrawn until it has the
    requested parity.  Units: points."""
    lo, hi = band or LEN["default"]
    while True:
        n = int(rng.integers(lo, hi + 1))
        if parity is None or n % 2 == parity:
            return n


def row(task, shard, i, system, user, asst, s_in, s_out, st, omit, style, layout, meta):
    return {"task": task, "kind": KINDS[task], "shard": shard, "i": i,
            "system": system, "user": user, "asst": asst,
            "series_in": [np.round(np.asarray(s, float), 6).tolist() for s in s_in],
            "series_out": [np.round(np.asarray(s, float), 6).tolist() for s in s_out],
            "stats": {"mean": int(st["mean"]), "scale": float(st["scale"])},
            "omit_stats": bool(omit), "style": style, "layout": layout,
            "answer_meta": meta}


# ---------------------------------------------------------------- task builders
def build_concat(rng, shard, i, amp):
    par = int(rng.integers(0, 4))                       # parity combo: 00,01,10,11
    L1 = rnd_len(rng, parity=par >> 1)
    L2 = rnd_len(rng, parity=par & 1)
    (p1, n1) = WL.draw_pat_noise(rng)
    (p2, n2) = WL.draw_pat_noise(rng)
    s1, s2 = WL.synth(p1, n1, L1, rng), WL.synth(p2, n2, L2, rng)
    amp.fit(s1, s2); s1, s2 = amp.mul(s1, s2)
    style = CR.draw_style(rng)
    first = int(rng.integers(1, 3))                     # which block goes first in the answer
    second = 3 - first
    out = np.concatenate([s1, s2] if first == 1 else [s2, s1])
    st = union_stats([s1, s2])
    amp.check(st)
    check_bounds([s1, s2, out], st)
    layout = draw_layout(rng)
    text = CR.compose_user(rng, CR.CONCAT,
                           {"A": CR.ref(style, first), "B": CR.ref(style, second)}, 2,
                           layout=layout)
    user = assemble_user(text, style, 2, layout)
    asst = CR.answer(rng, CR.ANS_TS, {}) + "\n" + PLACEHOLDER
    return row("concat", shard, i, T.pick_system(rng), user, asst,
               [s1, s2], [out], st, False, style, layout,
               {"order": [first, second], "parity": [L1 % 2, L2 % 2], "lens": [L1, L2]})


def build_positional_copy(rng, shard, i, amp):
    nb = int(rng.integers(2, 4))
    pats = list(rng.choice(WL.patterns(), size=nb, replace=False))
    series = []
    for p in pats:
        _, nz = WL.draw_pat_noise(rng, pats=[p])
        series.append(WL.synth(p, nz, rnd_len(rng, LEN["positional_copy"]), rng))
    amp.fit(*series); series = amp.mul_list(series)
    style = CR.draw_style(rng)
    tgt = int(rng.integers(1, nb + 1))
    st = union_stats(series)
    amp.check(st)
    check_bounds(series, st)
    omit = rng.random() < OMIT_STATS_P
    ordw = CR._ordinal(tgt) if tgt < nb or nb == 2 else str(rng.choice([CR._ordinal(tgt), "last"]))
    layout = draw_layout(rng)
    text = CR.compose_user(rng, CR.POSITIONAL_COPY,
                           {"ord": ordw, "T": CR.ref(style, tgt)}, nb, layout=layout)
    user = assemble_user(text, style, nb, layout)
    asst = CR.answer(rng, CR.ANS_TS, {}) + "\n" + PLACEHOLDER
    return row("positional_copy", shard, i, T.pick_system(rng), user, asst,
               series, [series[tgt - 1]], st, omit, style, layout,
               {"target": tgt, "n_blocks": nb})


_FAMILY = {"constant": "flat", "linear increase": "trend", "linear decrease": "trend",
           "exponential growth": "trend", "exponential decay": "trend",
           "sigmoid": "trend", "gaussian": "bump", "level shift": "shift",
           "sinusoidal wave": "periodic", "square wave": "periodic",
           "sawtooth wave": "periodic", "triangle wave": "periodic"}


def build_split(rng, shard, i, amp):
    while True:
        pA, pB = rng.choice(WL.patterns(), size=2, replace=False)
        boundary_given = rng.random() < 0.5
        if boundary_given or _FAMILY[str(pA)] != _FAMILY[str(pB)]:
            break
    _, nzA = WL.draw_pat_noise(rng, pats=[str(pA)])
    _, nzB = WL.draw_pat_noise(rng, pats=[str(pB)])
    # Half of the explicit-boundary examples give the boundary through an Index channel.
    # Both halves draw each PIECE from the length profile.
    with_idx = boundary_given and rng.random() < 0.5
    if with_idx:
        L1, L2 = (rnd_len(rng, LEN["split_idx"]), rnd_len(rng, LEN["split_idx"]))
    else:
        L1, L2 = (rnd_len(rng, LEN["split"]), rnd_len(rng, LEN["split"]))
    seg1, seg2 = WL.synth(str(pA), nzA, L1, rng), WL.synth(str(pB), nzB, L2, rng)
    full = np.concatenate([seg1, seg2])
    amp.fit(full); full = amp.mul(full)
    seg1, seg2 = full[:L1], full[L1:]        # re-slice: the pieces ARE the scaled series
    style = CR.draw_style(rng)
    st = union_stats([full])
    amp.check(st)
    check_bounds([full, seg1, seg2], st)
    layout = draw_layout(rng)
    idx_line, idx_meta = None, None
    if with_idx:
        idx_vals, start = policy.draw_int_index(rng, len(full))
        idx_line = index_line(idx_vals)
        idx_meta = {"form": "int", "start": start, "K": idx_vals[L1 - 1]}
        text = CR.compose_user(rng, CR.SPLIT_AT_IDX, {"K": idx_vals[L1 - 1]}, 1,
                               layout=layout)
    elif boundary_given:
        text = CR.compose_user(rng, CR.SPLIT_AT, {"k": L1}, 1, layout=layout)
    else:
        text = CR.compose_user(rng, CR.SPLIT_AUTO, {}, 1, layout=layout)
    user = assemble_user(text, style, 1, layout, idx_line=idx_line)
    # answer parts get WORD labels ("First part:"), never the style labels — the input
    # block is already "[1]"/"Series 1" and reusing that numbering would collide.
    asst = "\n".join([CR.answer(rng, CR.ANS_TWO_PARTS, {}),
                      "First part:", PLACEHOLDER,
                      "Second part:", PLACEHOLDER])
    return row("split", shard, i, T.pick_system(rng), user, asst,
               [full], [seg1, seg2], st, False, style, layout,
               {"boundary": L1, "boundary_given": boundary_given,
                "idx": idx_meta, "patterns": [str(pA), str(pB)]})


def _unique_shift(x: np.ndarray, L: int, k: int, st: dict) -> bool:
    """True iff shift k is the unique alignment: every wrong shift differs from the
    fragment by >= 0.02 z-units somewhere."""
    s2 = x[k:k + L]
    for s in range(0, len(x) - L + 1):
        if s == k:
            continue
        if np.max(np.abs(z_of(x[s:s + L], st) - z_of(s2, st))) < 0.02:
            return False
    return True


def build_lead_lag(rng, shard, i, amp):
    for _ in range(60):
        pat, nz = WL.draw_pat_noise(
            rng, noise_pool=[n for n in WL.noises() if n != "clean"])
        L = LP.draw(rng, LEN["lead_lag"])
        k = int(rng.integers(2, 17))
        x = WL.synth(pat, nz, L + k, rng)
        amp.fit(x); x = amp.mul(x)      # BEFORE the z-space uniqueness test
        st = union_stats([x])
        amp.check(st)
        if _unique_shift(x, L, k, st):
            break
    else:
        raise RuntimeError("lead_lag: no unique alignment in 60 draws")
    early, late = x[:L], x[k:]
    style = CR.draw_style(rng)
    early_pos = int(rng.integers(1, 3))
    series = [early, late] if early_pos == 1 else [late, early]
    check_bounds(series, st)
    omit = rng.random() < OMIT_STATS_P
    slots = {"A": CR.ref(style, 1), "B": CR.ref(style, 2)}
    use_dir = rng.random() < CR.DIRECTIVE_P
    layout = draw_layout(rng)
    if rng.random() < 0.5:      # magnitude question
        text = CR.compose_user(rng, CR.LEAD_LAG_K, slots, 2, "number", use_dir,
                               layout=layout)
        asst = number_answer(rng, k, use_dir)
        meta = {"question": "k", "k": k, "early_pos": early_pos}
    else:                        # direction question
        which = str(rng.choice(["earlier", "later"]))
        ans_idx = early_pos if which == "earlier" else 3 - early_pos
        text = CR.compose_user(rng, CR.LEAD_LAG_DIR[which], slots, 2, "label", use_dir,
                               layout=layout)
        asst = label_answer(rng, style, ans_idx, use_dir)
        meta = {"question": which, "k": k, "early_pos": early_pos, "answer_idx": ans_idx}
    user = assemble_user(text, style, 2, layout)
    return row("lead_lag", shard, i, T.pick_system(rng), user, asst,
               series, [], st, omit, style, layout, meta)


def build_locate_subseq(rng, shard, i, amp):
    # Half the rows carry an Index channel that labels block 1, and the answer is the Index
    # value at the start of the piece.  The other half use 1-based positions.
    with_idx = rng.random() < 0.5
    band = LEN["locate_idx" if with_idx else "locate"]
    for _ in range(60):
        pat, nz = WL.draw_pat_noise(
            rng, noise_pool=[n for n in WL.noises() if n != "clean"])
        L = LP.draw(rng, band)
        m = int(rng.integers(8, 25))
        p0 = int(rng.integers(0, L - m + 1))            # 0-based start
        x = WL.synth(pat, nz, L, rng)
        amp.fit(x); x = amp.mul(x)      # BEFORE the z-space uniqueness test
        st = union_stats([x])
        amp.check(st)
        frag = x[p0:p0 + m]
        ok = all(np.max(np.abs(z_of(x[s:s + m], st) - z_of(frag, st))) >= 0.02
                 for s in range(0, L - m + 1) if s != p0)
        if ok:
            break
    else:
        raise RuntimeError("locate_subseq: no unique position in 60 draws")
    style = CR.draw_style(rng)
    series = [x, frag]
    check_bounds(series, st)
    omit = rng.random() < OMIT_STATS_P
    use_dir = rng.random() < CR.DIRECTIVE_P
    layout = draw_layout(rng)
    idx_line, idx_meta, ans = None, None, p0 + 1
    pool = CR.LOCATE
    if with_idx:
        idx_vals, start = policy.draw_int_index(rng, L)
        idx_line, pool = index_line(idx_vals), CR.LOCATE_IDX
        ans = idx_vals[p0]
        idx_meta = {"form": "int", "start": start}
    text = CR.compose_user(rng, pool,
                           {"A": CR.ref(style, 1), "B": CR.ref(style, 2)},
                           2, "number", use_dir, layout=layout)
    asst = number_answer(rng, ans, use_dir)
    user = assemble_user(text, style, 2, layout, idx_line=idx_line)
    return row("locate_subseq", shard, i, T.pick_system(rng), user, asst,
               series, [], st, omit, style, layout,
               {"pos_1based": p0 + 1, "frag_len": m, "idx": idx_meta,
                "answer": ans})


def build_continuation_match(rng, shard, i, amp):
    L = LP.draw(rng, LEN["cont_match"])
    H = int(rng.integers(16, 49))
    pat, nz = WL.draw_pat_noise(rng)
    x = WL.synth(pat, nz, L + H, rng)
    ctx, true_cont = x[:L], x[L:]
    n_cand = int(rng.integers(2, 5))
    cands = [true_cont]
    guard = 0
    while len(cands) < n_cand:
        guard += 1
        assert guard < 60, "continuation_match: distractor drawing stuck"
        if rng.random() < 0.5 and L + H >= 2 * H:       # same-series wrong offset
            j = int(rng.integers(0, L + H - H + 1))
            if abs(j - L) < max(4, H // 4):
                continue
            d = x[j:j + H]
        else:                                            # fresh series fragment
            dp, dn = WL.draw_pat_noise(rng)
            d = WL.synth(dp, dn, H, rng)
        if all(np.max(np.abs(np.asarray(d) - np.asarray(c))) > 1e-9 for c in cands):
            cands.append(np.asarray(d))
    # the distractors' "not a duplicate" test above is a raw-unit tolerance, so the rescale
    # follows the whole draw; the union is context + every candidate
    amp.fit(ctx, *cands)
    ctx = amp.mul(ctx)
    cands = amp.mul_list(cands)
    perm = rng.permutation(n_cand)
    cands = [cands[j] for j in perm]
    correct = int(np.nonzero(perm == 0)[0][0]) + 2       # +1 for 1-based, +1 for ctx block
    style = CR.draw_style(rng)
    series = [ctx] + cands
    st = union_stats(series)
    amp.check(st)
    check_bounds(series, st)
    omit = rng.random() < OMIT_STATS_P
    is_gen = rng.random() < GEN_FRACTION
    slots = {"A": CR.ref(style, 1)}
    layout = draw_layout(rng)
    if is_gen:
        text = CR.compose_user(rng, CR.CONT_MATCH_GEN, slots, 1 + n_cand, layout=layout)
        asst = CR.answer(rng, CR.ANS_TS, {}) + "\n" + PLACEHOLDER
        s_out = [cands[correct - 2]]
    else:
        use_dir = rng.random() < CR.DIRECTIVE_P
        text = CR.compose_user(rng, CR.CONT_MATCH, slots, 1 + n_cand, "label", use_dir,
                               layout=layout)
        asst = label_answer(rng, style, correct, use_dir)
        s_out = []
    user = assemble_user(text, style, 1 + n_cand, layout)
    return row("continuation_match", shard, i, T.pick_system(rng), user, asst,
               series, s_out, st, omit, style, layout,
               {"correct": correct, "n_cand": n_cand, "gen": is_gen, "H": H})


def _lsq_slope(x: np.ndarray) -> float:
    t = np.arange(len(x), dtype=float)
    return float(np.polyfit(t, np.asarray(x, float), 1)[0])


def build_multi_qa(rng, shard, i, amp):
    prop = str(rng.choice(["spike", "higher_var", "higher_mean", "lower_mean",
                           "rising", "falling", "has_shift", "periodic"]))
    for _ in range(100):
        nb = int(rng.integers(2, 4))
        tgt = int(rng.integers(1, nb + 1))
        series, ok = [], True
        for b in range(1, nb + 1):
            is_t = (b == tgt)
            if prop == "spike":
                pat, _ = WL.draw_pat_noise(rng)
                nz = str(rng.choice(["positive spike", "negative spike",
                                     "positive-and-negative spike"])) if is_t \
                    else str(rng.choice(["clean", "smooth"]))
                if pat == "constant" and nz == "smooth":
                    nz = "clean"
            elif prop == "higher_var":
                # "fluctuates most strongly" = ROUGHNESS (std of first differences), not
                # range: structural amplitude (~100) would otherwise drown the noise.
                # Non-targets draw from NON-PERIODIC shapes (a fast clean sine has diff-std
                # comparable to gaussian noise and would blur the margin).
                if is_t:
                    pat = str(rng.choice([p for p in WL.patterns() if p != "constant"]))
                    nz = "noisy"
                else:
                    pat = str(rng.choice([p for p in WL.patterns()
                                          if p not in WL.PERIODIC]))
                    nz = "clean" if pat == "constant" else str(rng.choice(["clean", "smooth"]))
            elif prop in ("higher_mean", "lower_mean"):
                pat, nz = WL.draw_pat_noise(rng)
            elif prop in ("rising", "falling"):
                if is_t:
                    pat = str(rng.choice(["linear increase", "exponential growth"]
                                         if prop == "rising"
                                         else ["linear decrease", "exponential decay"]))
                else:
                    pat = str(rng.choice(["constant", "gaussian", "sinusoidal wave",
                                          "triangle wave"]))
                _, nz = WL.draw_pat_noise(rng, pats=[pat])
            elif prop == "has_shift":
                pat = "level shift" if is_t else str(rng.choice(
                    ["constant", "linear increase", "linear decrease", "gaussian",
                     "sinusoidal wave", "triangle wave", "sawtooth wave"]))
                _, nz = WL.draw_pat_noise(rng, pats=[pat])
            else:  # periodic
                pat = str(rng.choice(list(WL.PERIODIC))) if is_t else str(rng.choice(
                    ["constant", "linear increase", "linear decrease", "gaussian",
                     "exponential growth", "exponential decay", "sigmoid"]))
                _, nz = WL.draw_pat_noise(rng, pats=[pat])
            series.append(WL.synth(pat, nz, rnd_len(rng, LEN["multi_qa"]), rng))
        # numeric margin verification (facts must hold in the data, not by construction alone)
        if prop == "higher_var":
            rough = [float(np.std(np.diff(s))) for s in series]
            ok = rough[tgt - 1] >= 3.0 * max(v for j, v in enumerate(rough)
                                             if j != tgt - 1)
        elif prop in ("higher_mean", "lower_mean"):
            means = [float(np.mean(s)) for s in series]
            rest = [m for j, m in enumerate(means) if j != tgt - 1]
            gap = (means[tgt - 1] - max(rest)) if prop == "higher_mean" \
                else (min(rest) - means[tgt - 1])
            ok = gap >= 35.0
        elif prop in ("rising", "falling"):
            slopes = [_lsq_slope(s) * len(s) for s in series]     # net move
            t_v = slopes[tgt - 1] if prop == "rising" else -slopes[tgt - 1]
            ok = t_v >= 50.0 and all(abs(s) <= 20.0 for j, s in enumerate(slopes)
                                     if j != tgt - 1)
        if ok:
            break
    else:
        raise RuntimeError(f"multi_qa[{prop}]: margin not achieved in 100 draws")
    # the margins above (mean gap 35, net move 50/20, roughness ratio 3x) are stated in the
    # waveform library's units, so the row is rescaled only once a draw has been accepted
    amp.fit(*series); series = amp.mul_list(series)
    style = CR.draw_style(rng)
    st = union_stats(series)
    amp.check(st)
    check_bounds(series, st)
    omit = rng.random() < OMIT_STATS_P
    is_gen = rng.random() < GEN_FRACTION
    slots = {"prop": CR.PROP_CLAUSES[prop]}
    layout = draw_layout(rng)
    if is_gen:
        text = CR.compose_user(rng, CR.MULTI_QA_GEN, slots, nb, layout=layout)
        asst = CR.answer(rng, CR.ANS_TS, {}) + "\n" + PLACEHOLDER
        s_out = [series[tgt - 1]]
    else:
        use_dir = rng.random() < CR.DIRECTIVE_P
        text = CR.compose_user(rng, CR.MULTI_QA, slots, nb, "label", use_dir,
                               layout=layout)
        asst = label_answer(rng, style, tgt, use_dir)
        s_out = []
    user = assemble_user(text, style, nb, layout)
    return row("multi_qa", shard, i, T.pick_system(rng), user, asst,
               series, s_out, st, omit, style, layout,
               {"prop": prop, "target": tgt, "n_blocks": nb, "gen": is_gen})


BUILDERS = {"concat": build_concat, "positional_copy": build_positional_copy,
            "split": build_split, "lead_lag": build_lead_lag,
            "locate_subseq": build_locate_subseq,
            "continuation_match": build_continuation_match, "multi_qa": build_multi_qa}


# ---------------------------------------------------------------- shard building
def build_shard(task: str, shard: int, n: int, force: bool, shard_base: int,
                out_dir: Path, amp_mode: str = AMP.LEGACY,
                len_profile: str = LP.LEGACY) -> dict:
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
            r = BUILDERS[task](rng, shard, i, AMP.draw(amp_mode, ROOT_SEED, key))
            f.write(json.dumps(r) + "\n")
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
        description="build the multi-series ts_reasoning json shards")
    # default roster: every task except concat
    ap.add_argument("--tasks", nargs="*", default=sorted(set(BUILDERS) - {"concat"}))
    ap.add_argument("--n-per-task", type=int, default=100_000)
    ap.add_argument("--shard-size", type=int, default=12_500)
    ap.add_argument("--shard-base", type=int, default=SHARD_BASE)
    ap.add_argument("--out-dir", default=str(DEFAULT_JSON_DIR))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--peek", type=int, default=0,
                    help="print N examples per task instead of building")
    AMP.add_cli(ap)
    LP.add_cli(ap)
    args = ap.parse_args()

    apply_len_profile(args.len_profile)
    if args.peek:
        for task in args.tasks:
            print("=" * 78)
            for i in range(args.peek):
                key = (KINDS[task], 990_000, i)
                rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=key))
                r = BUILDERS[task](rng, 0, i, AMP.draw(args.amp_mode, ROOT_SEED, key))
                u = r["user"]
                for k, s in enumerate(r["series_in"]):
                    u = u.replace(PLACEHOLDER, f"<TS {len(s)}pt>", 1)
                a = r["asst"]
                for s in r["series_out"]:
                    a = a.replace(PLACEHOLDER, f"<TS {len(s)}pt>", 1)
                print(f"[{task}] SYSTEM: {r['system']}")
                print(f"USER  : {u}")
                print(f"ASST  : {a}")
                print(f"meta  : {r['answer_meta']}  omit_stats={r['omit_stats']} "
                      f"style={r['style']} layout={r['layout']}")
                print("-" * 78)
        return

    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = []
    for task in args.tasks:
        n_sh = -(-args.n_per_task // args.shard_size)
        for sh in range(n_sh):
            n = min(args.shard_size, args.n_per_task - sh * args.shard_size)
            jobs.append((task, sh, n))
    print(f"{TIER}: {len(args.tasks)} tasks, {len(jobs)} shards -> {args.out_dir}",
          flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_shard, t, sh, n, args.force, args.shard_base,
                          Path(args.out_dir), args.amp_mode, args.len_profile): (t, sh)
                for t, sh, n in jobs}
        for j, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            results.append(st)
            print(f"  [{j}/{len(jobs)}] {st['task']}__{st['shard']:05d}: "
                  f"{st['n_examples']:,} "
                  f"{'cached' if st.get('cached') else str(st['seconds']) + 's'}",
                  flush=True)
    total = sum(r["n_examples"] for r in results)
    print(f"done: {total:,} examples in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
