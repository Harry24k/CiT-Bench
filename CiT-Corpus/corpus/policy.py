"""Generation-side policy: the draws and probabilities shared by more than one builder.

These are dataset-construction choices, not number-format rules (`corpus.codec`).  They live
in one module because `generate_fc_imp` and `passes.corrupt` must draw the SAME layout coin,
and `generate_fc_imp`/`generate_arith`/`generate_reasoning`/`generate_legacy` must draw the
SAME index axes; a second copy of any of these constants would fork the data silently.

Every value below is part of the numerical contract of the built json: changing one changes
the data, not just its wording.  Formatting of an index channel is NOT here -- that is
`corpus.text.index_line` / `index_line_compressed` / `fmt_stamp`.
"""
from __future__ import annotations

import datetime as _dt

import numpy as np

from corpus import codec
from corpus.text import FREQ_DELTA

# `kind` id -> task name for the Chronos-based rows.  0-3 are written by `generate_fc_imp`,
# 4/5 by `passes.corrupt`, 6 by `passes.constraint`.
FI_KINDS = {0: "forecasting", 1: "imputation", 2: "imp_gap_part", 3: "imp_gap_full",
            4: "fc_corrupt", 5: "imp_corrupt", 6: "fc_constraint", 7: "fc_readout"}

# Instruction layout: the instruction stands before the TS block or reads back at it
# ("the series above").  One coin per row, in both the main builders and the corruption pass.
TS_FIRST_P = 0.5

# Imputation mask (kind 1): p ~ U(MASK_P_LO, MASK_P_HI) i.i.d. per point, redrawn until at
# least one point is hidden and one observed.
MASK_P_LO, MASK_P_HI = 0.1, 0.5

# Hole positions are enumerated in the instruction only when there are few of them, and then
# only half the time (so the model also sees the "some values are missing" phrasing).
POS_LIST_MAX = 10
POS_LIST_P = 0.5


def draw_int_index(rng: np.random.Generator, n: int) -> tuple[list[int], int]:
    """Integer index channel for `n` points -> (values, start).

    Half the rows start at 1, half at a random start in [2, 500]: a fixed origin would let
    the model read positions off the block length instead of the channel."""
    start = 1 if rng.random() < 0.5 else int(rng.integers(2, 501))
    return list(range(start, start + n)), start


def draw_date_axis(rng: np.random.Generator,
                   n: int) -> tuple[str, list[_dt.datetime]]:
    """Date index channel for `n` points -> (freq, timestamps).

    freq is drawn from `corpus.text.FREQ_DELTA` (15min / hourly / daily / weekly, in sorted
    key order -- the draw is part of the numerical contract) and the start is a random day
    in the decade from 2018-01-01, with a random time of day for the sub-daily
    frequencies."""
    freq = str(rng.choice(sorted(FREQ_DELTA)))
    day0 = _dt.date(2018, 1, 1) + _dt.timedelta(days=int(rng.integers(0, 3653)))
    if freq == "15min":
        t0 = _dt.datetime(day0.year, day0.month, day0.day,
                          int(rng.integers(0, 24)), int(rng.choice([0, 15, 30, 45])))
    elif freq == "hourly":
        t0 = _dt.datetime(day0.year, day0.month, day0.day, int(rng.integers(0, 24)))
    else:
        t0 = _dt.datetime(day0.year, day0.month, day0.day)
    return freq, [t0 + i * FREQ_DELTA[freq] for i in range(n)]


def row_stats(x_all) -> tuple[int, dict]:
    """Scale of one json row -> (k, stats block).

    `x_all` is the window (or the list of windows) the scale must cover, in raw units; k is
    the codec's scale exponent, so `|x| / 10**k <= 1` for every value passed in.

    The returned block is the row's `stats` field: `{"mean": 0, "scale": 10**k}`.  `mean`
    is a constant 0 kept for the json schema only; nothing reads it."""
    k = codec.scale_k(x_all)
    return k, {"mean": 0, "scale": codec.scale_of(k)}
