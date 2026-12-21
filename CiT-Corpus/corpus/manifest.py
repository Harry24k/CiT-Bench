"""Window manifest for the Chronos-based forecasting / imputation rows.

A manifest row is an INDEX, not data: (corpus, shard, row, start, l_in, l_out, l_out_req,
seed, flags, kind).  `generate_fc_imp` turns each row into one json row.  The waveform
generators need no manifest: they synthesise every series from a seed.

Sampling spec (per tier, `TIERS` below is the single source):
  L_in, L_out ~ U over the tier's window box, always L_out <= L_in / 2
  starts: K draws per series (K = clip(round(alpha * n_observed / 300), K_MIN, K_MAX_T))
  missing points:
      INPUT  : total miss_rate <= 0.20.
      OUTPUT : truncate, do not reject.  If a missing point falls inside the sampled
               output span, the output is cut back to just before it.  `l_out` is the
               REALISED length; `l_out_req` keeps the sampled one.  Only a window whose
               very first output point is missing is rejected.
      Missing therefore never appears in an answer.

Determinism (numeric contract -- do not reorder RNG draws):
  SeedSequence(root_seed, spawn_key=(corpus_id, shard_id)) -> one Generator per shard, so the
  result does not depend on how many worker processes run.  Per series, in file order:
      K_s      (derived, no RNG)
      then for each of K_s draws, retrying up to MAX_RETRIES:
          dual arm, long-band coin, tiny-window coin, L_in, L_out, start   <- this order
      then seed_ex                                          <- only for accepted draws
  `seed_ex` is stored (column `seed`) so everything `generate_fc_imp` draws (instruction,
  system prompt, answer prefix, masks, gap geometry) is reproducible from the manifest alone.

Incremental: one output parquet per (split, corpus, shard).  Shards already built are
skipped.  Partially-downloaded parquets are detected (footer unreadable / size unstable)
and skipped with an error entry rather than silently producing a short manifest.

Usage:
    python3 -m corpus.manifest --tier fi_v7 --workers 32
    python3 -m corpus.manifest --tier fi_v7 --stats-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from corpus.paths import ROOT

CHRONOS = ROOT / "data" / "chronos" / "training_corpus"
OUT_ROOT = ROOT / "outputs" / "manifests"

# ----------------------------------------------------------------- spec
ROOT_SEED = 20260805
# Window ranges are MODULE STATE set by main() from the tier; every draw site and histogram
# reads these four names.
L_IN_MIN, L_IN_MAX = 50, 200
L_OUT_MIN, L_OUT_MAX = 10, 100
TILE_MODE = False          # sequential tiling (gift tiers) vs K random draws (chronos tiers)
VAL_SERIES_MOD = 0         # gift tiers: every Nth series is val (0 = shard-level split)
MISS_RATE_MAX = 0.20        # the only input acceptance rule on missing points
# The output is TRUNCATED at the first missing point rather than the window being discarded.
# A realised length of 0 (first output point missing) is the only reject.
OUTPUT_TRUNCATE_AT_MISSING = True
L_OUT_REALIZED_MIN = 1
K_MIN, K_MAX = 1, 8
K_DIVISOR = 300.0           # K_s = clip(round(alpha * n_observed / 300), K_MIN, K_MAX)
# Per-tier overrides, set by resolve_tier().  K_MAX_T caps forecasting draws per series.
# IMPUTE = (L_min, L_max) enables ONE imputation candidate per series; None = off.
K_MAX_T = K_MAX
IMPUTE = None
TINY_P = 0.0          # fraction of forecasting windows drawn with a very short input
FLAT_KEEP_P = 0.0     # probability a flat->flat window is kept instead of rejected
DUAL_P = 0.0          # fraction of forecasting windows on the dual-input arm
DUAL_WINDOW = None    # L_in band of the dual arm (L_out is shared)
# LONG_BAND = (LO, HI, FRAC): FRAC of the forecasting draws take a LONG history,
# L_in ~ U{LO, min(HI, n - L_OUT_MIN)}.  Every rng draw it adds is inside `if LONG_BAND`.
LONG_BAND = None
# FI_MOD > 0 partitions SERIES between the two tasks: series with row % FI_MOD == FI_MOD-1
# are imputation-only, the rest forecasting-only.  FI_MOD = 4 -> fc:imp = 3:1.  0 = off
# (both tasks draw from every series).
FI_MOD = 0
MAX_RETRIES = 8

CORPORA = {0: ("tsmixup", "tsmixup_10m", 200), 1: ("kernelsynth", "kernel_synth_1m", 20)}

# GiftEvalPretrain corpus (the `gift1ep` tier), expected flattened under
# data/gift_flat/<dataset>/part-*.parquet, one univariate series per row.  Dataset dirs map
# to corpus ids GIFT_BASE + index(sorted names).
GIFT_BASE = 100
GIFT_ROOT = ROOT / "data" / "gift_flat"


def gift_registry():
    names = sorted(d.name for d in GIFT_ROOT.iterdir()
                   if d.is_dir() and (d / "done.json").exists())
    return {GIFT_BASE + i: n for i, n in enumerate(names)}

# Shards marked `vocab_fit_shard` in the per-shard stats; `resolve_tier` asserts that no val
# shard is in this set.
VOCAB_FIT_SHARDS = {(0, 0), (0, 1), (1, 0)}

# missing-rate buckets
BUCKET_EDGES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.01]
BUCKET_NAMES = ["0%", "(0,5]%", "(5,10]%", "(10,20]%", "(20,30]%", "(30,50]%", ">50%"]

TIERS = {
    # dev: a small fixed set of train shards and a val split.
    "dev": {"train": {0: list(range(10)), 1: [0, 1]},
            "val":   {0: [120, 121], 1: [18]}},
    # main: every shard present at run time, minus the val shards.
    "main": {"train": "ALL_MINUS_VAL", "val": {0: [120, 121], 1: [18]}},
    # devlong: dev's exact shards, longer windows -- L_in ~ U{256..512}, L_out ~ U{32..128},
    # same L_out <= L_in/2 rule.
    "devlong": {"train": {0: list(range(10)), 1: [0, 1]},
                "val":   {0: [120, 121], 1: [18]},
                "window": (256, 512, 32, 128)},
    # mainlong: every shard, devlong's windows.
    "mainlong": {"train": "ALL_MINUS_VAL", "val": {0: [120, 121], 1: [18]},
                 "window": (256, 512, 32, 128)},
    # mainmix: L_in 32-512 / L_out 16-128.  L_out <= L_in/2 makes L_in's effective floor
    # 2*L_OUT_MIN for any draw.
    "mainmix": {"train": "ALL_MINUS_VAL", "val": {0: [120, 121], 1: [18]},
                "window": (32, 512, 16, 128)},
    # gift1ep: GiftEvalPretrain corpus, sequential tiling (inputs partition each series;
    # outputs overlap the next input).  Same window bands as mainmix.  No val split.
    "gift1ep": {"corpus": "gift", "tile": True, "window": (32, 512, 16, 128)},
    # mainmixfull: mainmix's windows, every shard in train, no val split.
    "mainmixfull": {"train": "ALL_MINUS_VAL", "val": {},
                    "window": (32, 512, 16, 128)},
    # forecasting_imputation: forecasting + imputation, every shard, no val.  Series are
    # PARTITIONED 3:1 between the tasks (fi_mod=4: row % 4 == 3 -> imputation-only, else
    # forecasting-only) and BOTH tasks draw exactly ONE window per series (k_max=1).
    #  * forecasting: mainmix window bands, one draw per forecasting series.
    #  * imputation: one candidate per imputation series from the LONGEST gap-free run;
    #    L ~ U{16, min(128, H)}, series with H < 16 dropped, constant windows rejected.
    #    Manifest rows carry kind=1 and a CLEAN window (l_out == l_in == L); the artificial
    #    mask is drawn by `generate_fc_imp` from the row seed.
    "forecasting_imputation": {"train": "ALL_MINUS_VAL", "val": {},
               "window": (32, 512, 16, 128), "k_max": 1, "impute": (16, 128),
               "fi_mod": 4},
    # fi_v4: the same structure with the window lengths halved -- L_in U{16,256},
    # L_out U{8,64}, imputation candidate L U{8, min(64, H)}.
    "fi_v4": {"train": "ALL_MINUS_VAL", "val": {},
              "window": (16, 256, 8, 64), "k_max": 1, "impute": (8, 64),
              "fi_mod": 4},
    # fi_v5: fi_v4 plus (1) very short inputs -- TINY_P (3%) of the forecasting windows use
    # L_in ~ U{4,15}, L_out ~ U{2, L_in/2}; (2) flat->flat windows pass with probability
    # FLAT_KEEP_P (50%) instead of being rejected outright.
    "fi_v5": {"train": "ALL_MINUS_VAL", "val": {},
              "window": (16, 256, 8, 64), "k_max": 1, "impute": (8, 64),
              "fi_mod": 4, "tiny_p": 0.03, "flat_keep_p": 0.5},
    # fi_v6: 50% of the forecasting windows go on the dual-input arm (L_in U{8,128}, flag
    # bit 5) and 50% on the other arm (L_in U{16,256}).  L_out U{4,48} on both.  The
    # tiny-input and flat rules stay.
    "fi_v6": {"train": "ALL_MINUS_VAL", "val": {},
              "window": (16, 256, 4, 48), "k_max": 1, "impute": (8, 128),
              "fi_mod": 4, "tiny_p": 0.03, "flat_keep_p": 0.5, "dual_p": 0.5,
              "dual_window": (8, 128)},
    # fi_v7: fi_v6 with every forecasting window on the dual-input arm (L_in 8-128).
    "fi_v7": {"train": "ALL_MINUS_VAL", "val": {},
              "window": (16, 256, 4, 48), "k_max": 1, "impute": (8, 128),
              "fi_mod": 4, "tiny_p": 0.03, "flat_keep_p": 0.5, "dual_p": 1.0,
              "dual_window": (8, 128)},
    # fi_v8: fi_v7 plus a LONG-HISTORY band.  `long_band = (LO, HI, FRAC)`: FRAC of the
    # forecasting draws take L_in ~ U{LO, min(HI, n - L_OUT_MIN)} instead of the normal band,
    # and are marked with flag bit 6.  A window needs n >= L_in + L_out, so the realised
    # band is limited by the series lengths; see `l_in_long` in the tier summary.
    "fi_v8": {"train": "ALL_MINUS_VAL", "val": {},
              "window": (16, 256, 4, 48), "k_max": 1, "impute": (8, 128),
              "fi_mod": 4, "tiny_p": 0.03, "flat_keep_p": 0.5, "dual_p": 1.0,
              "dual_window": (8, 128), "long_band": (512, 2048, 0.3)},
    # fi_v9: fi_v7 with every length band on a POWER-OF-TWO boundary, and wider --
    # forecasting L_in ~ U{8, 256}, L_out ~ U{4, 64}, imputation L ~ U{32, 256}.  The
    # `L_out <= L_in/2` rule is unchanged.  The tiny arm (3% of draws, L_in ~ U{4,15}) still
    # reaches below the floor of 8.
    "fi_v9": {"train": "ALL_MINUS_VAL", "val": {},
              "window": (8, 256, 4, 64), "k_max": 1, "impute": (32, 256),
              "fi_mod": 4, "tiny_p": 0.03, "flat_keep_p": 0.5, "dual_p": 1.0,
              "dual_window": (8, 256)},
}


def shard_path(corpus_id: int, shard: int) -> Path:
    if corpus_id >= GIFT_BASE:
        name = gift_registry()[corpus_id]
        return GIFT_ROOT / name / f"part-{shard:05d}.parquet"
    _, sub, total = CORPORA[corpus_id]
    stem = "train-{:05d}-of-{:05d}.parquet".format(shard, total)
    return CHRONOS / sub / stem


def bucket_of(rate: float) -> int:
    if rate <= 0.0:
        return 0
    for i in range(1, len(BUCKET_EDGES)):
        if rate <= BUCKET_EDGES[i]:
            return i
    return len(BUCKET_NAMES) - 1


# ------------------------------------------------------------- per-series work
def missing_runs(fin: np.ndarray):
    """-> (starts, ends) of maximal missing runs (half-open). Empty arrays if none."""
    if fin.all():
        return None
    d = np.diff(np.concatenate(([0], (~fin).view(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return starts, ends


def first_missing(runs, lo: int, hi: int) -> int:
    """Index of the first missing point in [lo, hi), or -1 if the span is complete."""
    starts, ends = runs
    i = np.searchsorted(ends, lo, side="right")   # first run that ends after lo
    if i >= len(starts):
        return -1
    s = int(starts[i])
    if s >= hi:
        return -1
    return max(s, lo)


def miss_rate(cum_missing, lo: int, hi: int) -> float:
    """Fraction of x[lo:hi] that is missing, in O(1)."""
    return float(cum_missing[hi] - cum_missing[lo]) / (hi - lo)


def build_shard(corpus_id: int, shard: int, split: str, tier: str,
                alpha: float, force: bool):
    """Build one shard's manifest. Runs in a worker process."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    kind = (gift_registry()[corpus_id] if corpus_id >= GIFT_BASE
            else CORPORA[corpus_id][0])
    out_dir = OUT_ROOT / tier / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{kind}__{shard:05d}.parquet"
    stat_p = out_dir / f"{kind}__{shard:05d}.stats.json"

    if out_p.exists() and stat_p.exists() and not force:
        return json.loads(stat_p.read_text()) | {"cached": True}

    src = shard_path(corpus_id, shard)
    if not src.exists():
        return {"corpus": kind, "shard": shard, "split": split, "error": "missing_file"}

    # Guard against reading a parquet that is still being downloaded: the footer is written
    # last, so a truncated file fails here instead of yielding a short manifest.
    t0 = time.time()
    try:
        size_a = src.stat().st_size
        pf = pq.ParquetFile(src)
        n_rows_meta = pf.metadata.num_rows
        time.sleep(0.05)
        if src.stat().st_size != size_a:
            return {"corpus": kind, "shard": shard, "split": split, "error": "size_unstable"}
    except Exception as e:
        return {"corpus": kind, "shard": shard, "split": split,
                "error": f"unreadable: {type(e).__name__}"}

    rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=(corpus_id, shard)))

    c_corpus, c_shard, c_row, c_start = [], [], [], []
    c_lin, c_lout, c_lout_req, c_seed, c_flags = [], [], [], [], []
    c_kind = []                 # 0 = forecasting, 1 = imputation

    n_series = n_short = 0
    n_requested = n_accepted = 0
    rej = {"miss_rate_in": 0, "output_first_missing": 0, "constant": 0}
    if IMPUTE is not None:
        rej["imp_run_short"] = 0
        rej["imp_constant"] = 0
    n_impute = 0
    n_long = n_long_ineligible = 0
    imp_hist = np.zeros(L_IN_MAX + 1, dtype=np.int64)
    n_truncated = 0
    bkt_in = [0] * len(BUCKET_NAMES)
    bkt_out = [0] * len(BUCKET_NAMES)
    n_flag_const = n_flag_floor = 0
    # the long band draws ABOVE L_IN_MAX, so the input histogram is sized by the widest band
    lin_hist = np.zeros(max(L_IN_MAX, LONG_BAND[1] if LONG_BAND else 0) + 1, dtype=np.int64)
    lout_hist = np.zeros(L_OUT_MAX + 1, dtype=np.int64)       # realised
    lout_req_hist = np.zeros(L_OUT_MAX + 1, dtype=np.int64)   # sampled

    row_idx = 0
    for batch in pf.iter_batches(batch_size=2000, columns=["target"]):
        col = batch.column("target")
        if isinstance(col, pa.ChunkedArray):
            col = col.combine_chunks()
        offs = col.offsets.to_numpy()
        vals = col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        for j in range(len(col)):
            r = row_idx
            row_idx += 1
            if VAL_SERIES_MOD:
                # gift tiers: series-level split, every VAL_SERIES_MODth series is val.
                # Both splits scan the same shard; each keeps only its own rows.
                is_val = (r % VAL_SERIES_MOD == 0)
                if is_val != (split == "val"):
                    continue
            x = vals[offs[j]:offs[j + 1]]
            n = len(x)
            n_series += 1
            if n < L_IN_MIN + L_OUT_MIN:
                n_short += 1
                continue

            fin = np.isfinite(x)
            n_obs = int(fin.sum())
            runs = missing_runs(fin)
            cum_missing = np.concatenate(([0], np.cumsum(~fin)))

            if TILE_MODE:
                # SEQUENTIAL TILING: inputs partition the series left-to-right with NO
                # overlap; each output overlaps the NEXT window's input.  Lengths are drawn
                # from the tier's window bands, capped so the pair always fits; when the
                # remainder cannot host a minimal window, the tail is dropped.
                draws = []
                pos = 0
                while pos + L_IN_MIN + L_OUT_MIN <= n:
                    li_hi = min(L_IN_MAX, n - pos - L_OUT_MIN)
                    L_in_t = int(rng.integers(L_IN_MIN, li_hi + 1))
                    hi_out_t = min(L_OUT_MAX, L_in_t // 2, n - pos - L_in_t)
                    if hi_out_t < L_OUT_MIN:
                        # tail too tight for this draw -- clamp the input so an output fits
                        L_in_t = min(li_hi, max(L_IN_MIN, (n - pos - L_OUT_MIN)))
                        hi_out_t = min(L_OUT_MAX, L_in_t // 2, n - pos - L_in_t)
                        if hi_out_t < L_OUT_MIN:
                            break
                    L_out_t = int(rng.integers(L_OUT_MIN, hi_out_t + 1))
                    draws.append((pos, L_in_t, L_out_t))
                    pos += L_in_t                 # inputs tile; outputs overlap next input
            else:
                K = int(np.clip(round(alpha * n_obs / K_DIVISOR), K_MIN, K_MAX_T))
                if FI_MOD and r % FI_MOD == FI_MOD - 1:
                    K = 0               # imputation-only series (fi_mod partition)
                draws = [None] * K
            for _draw in draws:
                n_requested += 1
                dual = long_w = False
                for _try in range(1 if TILE_MODE else MAX_RETRIES):
                    if TILE_MODE:
                        s, L_in, L_out = _draw
                        need = L_in + L_out
                    else:
                        dual = bool(DUAL_P) and rng.random() < DUAL_P  # draw the arm
                        # Long-history band.  The coin is ALWAYS drawn when the tier has a
                        # band (never conditioned on the series), so the stream does not
                        # depend on the corpus; a series too short for the band falls
                        # through to the normal bands and is counted, never dropped.
                        long_w = bool(LONG_BAND) and rng.random() < LONG_BAND[2]
                        if long_w and n >= LONG_BAND[0] + L_OUT_MIN:
                            # per-series cap: HI is what the series can actually host
                            lo_l = LONG_BAND[0]
                            hi_l = min(LONG_BAND[1], n - L_OUT_MIN)
                            L_in = int(rng.integers(lo_l, hi_l + 1))
                            hi_out = min(L_OUT_MAX, L_in // 2, n - L_in)
                            if hi_out < L_OUT_MIN:
                                continue
                            L_out = int(rng.integers(L_OUT_MIN, hi_out + 1))
                        elif TINY_P and rng.random() < TINY_P:
                            # tiny inputs: L_in 4-15, L_out 2-(L_in//2)
                            if long_w:
                                n_long_ineligible += 1      # counted per ATTEMPT, like `rej`
                            L_in = int(rng.integers(4, 16))
                            L_out = int(rng.integers(2, max(2, L_in // 2) + 1))
                        elif dual:
                            # dual-input arm: its own L_in band
                            if long_w:
                                n_long_ineligible += 1      # counted per ATTEMPT, like `rej`
                            lo_d, hi_d = DUAL_WINDOW
                            L_in = int(rng.integers(lo_d, hi_d + 1))
                            hi_out = min(L_OUT_MAX, L_in // 2)
                            if hi_out < L_OUT_MIN:
                                continue
                            L_out = int(rng.integers(L_OUT_MIN, hi_out + 1))
                        else:
                            if long_w:
                                n_long_ineligible += 1      # counted per ATTEMPT, like `rej`
                            L_in = int(rng.integers(L_IN_MIN, L_IN_MAX + 1))
                            hi_out = min(L_OUT_MAX, L_in // 2)
                            if hi_out < L_OUT_MIN:
                                continue
                            L_out = int(rng.integers(L_OUT_MIN, hi_out + 1))
                        need = L_in + L_out
                        if n < need:
                            continue
                        s = int(rng.integers(0, n - need + 1))

                    if runs is None:
                        mr_i, fm = 0.0, -1
                    else:
                        mr_i = miss_rate(cum_missing, s, s + L_in)
                        fm = first_missing(runs, s + L_in, s + need)
                    if mr_i > MISS_RATE_MAX:
                        rej["miss_rate_in"] += 1
                        continue

                    # Output: truncate at the first missing point instead of discarding.
                    L_out_req = L_out
                    if fm >= 0:
                        L_out = fm - (s + L_in)
                        if L_out < L_OUT_REALIZED_MIN:
                            rej["output_first_missing"] += 1
                            continue
                    # Do NOT count the truncation here -- the window can still be rejected
                    # below (constant window).
                    was_truncated = fm >= 0
                    need = L_in + L_out

                    xin = x[s:s + L_in]
                    obs_in = xin[np.isfinite(xin)]
                    std = float(obs_in.std()) if obs_in.size else 0.0
                    is_const = std == 0.0
                    if is_const:
                        xout = x[s + L_in:s + need]
                        obs_out = xout[np.isfinite(xout)]
                        # Input flat AND output the same flat value: rejected, or kept with
                        # probability FLAT_KEEP_P.
                        if obs_out.size == 0 or (obs_out == obs_in[0]).all():
                            if not (FLAT_KEEP_P and rng.random() < FLAT_KEEP_P):
                                rej["constant"] += 1
                                continue

                    # The output bucket is always 0: after truncation the realised output
                    # span is complete by construction.
                    b_i, b_o = bucket_of(mr_i), 0
                    assert not np.isnan(x[s + L_in:s + need]).any(), \
                        "NaN survived output truncation"
                    # Flag bits: 0 = constant input, 1 = input std below 0.01, 2-4 = input
                    # missing-rate bucket, 5 = dual-input arm, 6 = long band.
                    is_long = bool(LONG_BAND) and L_in >= LONG_BAND[0] and long_w
                    flags = (int(is_const) | (int(0.0 < std < 0.01) << 1)
                             | (b_i << 2) | (int(dual) << 5) | (int(is_long) << 6))
                    n_long += int(is_long)
                    n_truncated += int(was_truncated)
                    n_flag_const += int(is_const)
                    n_flag_floor += int(0.0 < std < 0.01)
                    bkt_in[b_i] += 1
                    bkt_out[b_o] += 1
                    lin_hist[L_in] += 1
                    lout_hist[L_out] += 1
                    lout_req_hist[L_out_req] += 1

                    c_corpus.append(corpus_id); c_shard.append(shard); c_row.append(r)
                    c_start.append(s); c_lin.append(L_in); c_lout.append(L_out)
                    c_lout_req.append(L_out_req)
                    c_seed.append(int(rng.integers(1, 2 ** 63)))
                    c_flags.append(flags)
                    c_kind.append(0)
                    n_accepted += 1
                    break

            # ---- imputation candidate: exactly ONE per series, taken from the LONGEST
            # gap-free run.  L ~ U{lo, min(hi, H)}, H = longest run; H < lo drops the series.
            # The stored window is CLEAN by construction (l_out == l_in); the artificial mask
            # is drawn later from the stored seed.  Constant windows are rejected.
            if IMPUTE is not None and (not FI_MOD or r % FI_MOD == FI_MOD - 1):
                imp_lo, imp_hi = IMPUTE
                n_requested += 1
                if runs is None:
                    run_s, H = 0, n
                else:
                    d = np.diff(np.concatenate(([0], fin.view(np.int8), [0])))
                    rs_ = np.flatnonzero(d == 1)
                    re_ = np.flatnonzero(d == -1)
                    li = int(np.argmax(re_ - rs_))
                    run_s, H = int(rs_[li]), int(re_[li] - rs_[li])
                if H < imp_lo:
                    rej["imp_run_short"] += 1
                else:
                    L = int(rng.integers(imp_lo, min(imp_hi, H) + 1))
                    s = run_s + int(rng.integers(0, H - L + 1))
                    stdw = float(x[s:s + L].std())
                    if stdw == 0.0:
                        rej["imp_constant"] += 1
                    else:
                        imp_hist[L] += 1
                        c_corpus.append(corpus_id); c_shard.append(shard)
                        c_row.append(r); c_start.append(s)
                        c_lin.append(L); c_lout.append(L); c_lout_req.append(L)
                        c_seed.append(int(rng.integers(1, 2 ** 63)))
                        c_flags.append(int(0.0 < stdw < 0.01) << 1)
                        c_kind.append(1)
                        n_impute += 1
                        n_accepted += 1

    tbl = pa.table({
        "corpus": pa.array(c_corpus, pa.uint8()),
        "shard": pa.array(c_shard, pa.uint16()),
        "row": pa.array(c_row, pa.uint32()),
        "start": pa.array(c_start, pa.uint32()),
        "l_in": pa.array(c_lin, pa.uint16()),
        "l_out": pa.array(c_lout, pa.uint16()),
        "l_out_req": pa.array(c_lout_req, pa.uint16()),
        "seed": pa.array(c_seed, pa.uint64()),
        "flags": pa.array(c_flags, pa.uint8()),
        "kind": pa.array(c_kind, pa.uint8()),   # 0 = forecasting, 1 = imputation
    })
    pq.write_table(tbl, out_p, compression="zstd")

    def hist_pack(h):
        nz = np.flatnonzero(h)
        return {"min": int(nz.min()), "max": int(nz.max()),
                "mean": round(float((np.arange(len(h)) * h).sum() / h.sum()), 3),
                "p50": int(np.searchsorted(np.cumsum(h), h.sum() * 0.5))} if h.sum() else {}

    st = {
        "tier": tier, "split": split, "corpus": kind, "corpus_id": corpus_id, "shard": shard,
        "src": src.name, "src_rows": n_rows_meta,
        "vocab_fit_shard": (corpus_id, shard) in VOCAB_FIT_SHARDS,
        "alpha": alpha,
        "n_series": n_series, "n_series_too_short": n_short,
        "n_requested": n_requested, "n_accepted": n_accepted,
        "accept_pct": round(100.0 * n_accepted / max(n_requested, 1), 3),
        "n_impute": n_impute, "imp_l": hist_pack(imp_hist),
        "n_long": n_long, "n_long_ineligible": n_long_ineligible,
        "long_pct": round(100.0 * n_long / max(n_accepted, 1), 3),
        "l_in_long": (hist_pack(np.where(np.arange(len(lin_hist)) >= LONG_BAND[0],
                                         lin_hist, 0)) if LONG_BAND else {}),
        "rejections": rej,
        "miss_bucket_in": dict(zip(BUCKET_NAMES, bkt_in)),
        "miss_bucket_out": dict(zip(BUCKET_NAMES, bkt_out)),
        "n_flag_constant": n_flag_const, "n_flag_std_floor": n_flag_floor,
        "l_in": hist_pack(lin_hist),
        "l_out_realized": hist_pack(lout_hist),
        "l_out_sampled": hist_pack(lout_req_hist),
        "l_out_realized_lt10_pct": round(100.0 * lout_hist[:10].sum() / max(n_accepted, 1), 3),
        "n_truncated": n_truncated,
        "truncated_pct": round(100.0 * n_truncated / max(n_accepted, 1), 3),
        "seconds": round(time.time() - t0, 1),
        # relative to ROOT when it is under ROOT, absolute otherwise
        "out": str(out_p.relative_to(ROOT)) if out_p.is_relative_to(ROOT) else str(out_p),
        "cached": False,
    }
    stat_p.write_text(json.dumps(st, indent=2))
    return st


# ------------------------------------------------------------------ tier logic
def resolve_tier(tier: str):
    cfg = TIERS[tier]
    if "window" in cfg:
        global L_IN_MIN, L_IN_MAX, L_OUT_MIN, L_OUT_MAX
        L_IN_MIN, L_IN_MAX, L_OUT_MIN, L_OUT_MAX = cfg["window"]
    global TILE_MODE, VAL_SERIES_MOD, K_MAX_T, IMPUTE
    TILE_MODE = bool(cfg.get("tile", False))
    VAL_SERIES_MOD = int(cfg.get("val_series_mod", 0))
    global FI_MOD
    K_MAX_T = int(cfg.get("k_max", K_MAX))
    IMPUTE = cfg.get("impute")
    global TINY_P, FLAT_KEEP_P, DUAL_P, DUAL_WINDOW, LONG_BAND
    TINY_P = float(cfg.get("tiny_p", 0.0))
    FLAT_KEEP_P = float(cfg.get("flat_keep_p", 0.0))
    DUAL_P = float(cfg.get("dual_p", 0.0))
    DUAL_WINDOW = cfg.get("dual_window")
    LONG_BAND = cfg.get("long_band")
    FI_MOD = int(cfg.get("fi_mod", 0))
    if cfg.get("corpus") == "gift":
        reg = gift_registry()
        jobs = []
        for cid, name in reg.items():
            parts = sorted((GIFT_ROOT / name).glob("part-*.parquet"))
            # train and val read the SAME shards; the split is by row (series) index,
            # val_series_mod, applied inside build_shard.  Emit one job per (shard, split).
            jobs += [(cid, k, "train") for k in range(len(parts))]
        return jobs
    val = cfg["val"]
    train = cfg["train"]
    if train == "ALL_MINUS_VAL":
        train = {}
        for cid, (_, sub, total) in CORPORA.items():
            have = sorted(s for s in range(total) if shard_path(cid, s).exists())
            train[cid] = [s for s in have if s not in val.get(cid, [])]
    jobs = []
    for split, spec in (("train", train), ("val", val)):
        for cid, shards in spec.items():
            for s in shards:
                jobs.append((cid, s, split))
    # No val shard may be one of VOCAB_FIT_SHARDS.
    for cid, s, split in jobs:
        if split == "val":
            assert (cid, s) not in VOCAB_FIT_SHARDS, \
                f"val shard {CORPORA[cid][0]}#{s} was used to fit the vocab"
    return jobs


def main():
    # both are module globals the worker processes inherit at fork, so they must be set here
    # (before the pool) and declared before argparse reads OUT_ROOT for its default
    global IMPUTE, OUT_ROOT, L_IN_MIN, L_IN_MAX, L_OUT_MIN, L_OUT_MAX
    global DUAL_WINDOW, LONG_BAND
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=list(TIERS), default="dev")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stats-only", action="store_true",
                    help="aggregate existing per-shard stats without building")
    # Overrides of the tier's bands.  Omitting them keeps the tier's values; any of them
    # changes the whole rng stream, so an override must go to a NEW --out-root/tier, never
    # over a built manifest.
    ap.add_argument("--imp-window", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                    help="override the tier's imputation window band `impute` (fi_v7 = "
                         "8 128).  A series whose longest gap-free run is shorter than LO "
                         "makes no draw at all, so every later series shifts")
    ap.add_argument("--fc-window", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                    help="L_in band of the non-dual forecasting arm (fi_v7/v8 = 16 256)")
    ap.add_argument("--fc-out", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                    help="L_out band, shared by every forecasting arm (fi_v7/v8 = 4 48).  "
                         "L_out <= L_in/2 still binds")
    ap.add_argument("--dual-window", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                    help="L_in band of the dual-input arm (fi_v7/v8 = 8 128)")
    ap.add_argument("--long-band", nargs=3, default=None, metavar=("LO", "HI", "FRAC"),
                    help="long-history mixture: FRAC of the forecasting draws take L_in ~ "
                         "U{LO, min(HI, n - L_out_min)} (fi_v8 = 512 2048 0.3)")
    ap.add_argument("--out-root", default=str(OUT_ROOT),
                    help="where <tier>/<split>/ is written")
    ap.add_argument("--shards", type=int, default=0,
                    help="build only N jobs, SPREAD evenly over the tier's job list (0 = "
                         "all), so the subset keeps the tier's corpus mix")
    args = ap.parse_args()

    jobs = resolve_tier(args.tier)
    if args.imp_window:
        IMPUTE = (int(args.imp_window[0]), int(args.imp_window[1]))
        print(f"[manifest] imputation band overridden: impute={IMPUTE}")
    if args.fc_window:
        L_IN_MIN, L_IN_MAX = int(args.fc_window[0]), int(args.fc_window[1])
    if args.fc_out:
        L_OUT_MIN, L_OUT_MAX = int(args.fc_out[0]), int(args.fc_out[1])
    if args.dual_window:
        DUAL_WINDOW = (int(args.dual_window[0]), int(args.dual_window[1]))
    if args.long_band:
        LONG_BAND = (int(args.long_band[0]), int(args.long_band[1]),
                     float(args.long_band[2]))
    assert L_OUT_MIN <= L_OUT_MAX and L_IN_MIN <= L_IN_MAX, "empty window band"
    assert not LONG_BAND or (LONG_BAND[0] <= LONG_BAND[1] and 0.0 <= LONG_BAND[2] <= 1.0), \
        f"bad --long-band {LONG_BAND}"
    # the resolved bands, printed once
    print(f"[manifest] bands: L_in={(L_IN_MIN, L_IN_MAX)} L_out={(L_OUT_MIN, L_OUT_MAX)} "
          f"dual={DUAL_WINDOW} long={LONG_BAND} impute={IMPUTE}")
    OUT_ROOT = Path(args.out_root)
    if args.shards and args.shards < len(jobs):
        # linspace, not a stride or a prefix: it spans the WHOLE list, so the corpus mix of
        # the subset matches the tier's
        import numpy as _np
        idx = sorted({int(round(i)) for i in
                      _np.linspace(0, len(jobs) - 1, args.shards)})
        jobs = [jobs[i] for i in idx]
    out_dir = OUT_ROOT / args.tier
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"tier={args.tier} jobs={len(jobs)} alpha={args.alpha} workers={args.workers}")

    results = []
    if args.stats_only:
        for cid, s, split in jobs:
            kind = gift_registry()[cid] if cid >= GIFT_BASE else CORPORA[cid][0]
            p = OUT_ROOT / args.tier / split / f"{kind}__{s:05d}.stats.json"
            if p.exists():
                results.append(json.loads(p.read_text()))
    else:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(build_shard, cid, s, split, args.tier, args.alpha, args.force):
                    (cid, s, split) for cid, s, split in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                st = f.result()
                results.append(st)
                tag = "cached" if st.get("cached") else st.get("error", "ok")
                print(f"  [{i}/{len(jobs)}] {st.get('corpus')}#{st.get('shard')} "
                      f"{st.get('split')}: {tag} "
                      f"windows={st.get('n_accepted', 0):,} "
                      f"accept={st.get('accept_pct', 0)}%", flush=True)
        print(f"built in {time.time() - t0:.1f}s")

    agg = aggregate(results, args.tier, args.alpha)
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2))
    print(json.dumps({k: v for k, v in agg.items() if k != "per_split"}, indent=2)[:2000])
    print(f"\nwrote {out_dir / 'summary.json'}")


def aggregate(results, tier, alpha):
    ok = [r for r in results if "error" not in r]
    # shards that accept nothing carry no l_in/l_out blocks: keep them out of the weighted
    # means
    ok = [r for r in ok if r.get("n_accepted", 0) > 0]
    errs = [r for r in results if "error" in r]
    out = {"tier": tier, "alpha": alpha, "created": "2026-08-05",
           "spec": {"L_in": [L_IN_MIN, L_IN_MAX], "L_out": [L_OUT_MIN, L_OUT_MAX],
                    "constraint": "L_out <= L_in/2",
                    "parity": "1-point tokens absorb odd lengths; label is exactly L_out",
                    "miss_rate_max_input": MISS_RATE_MAX,
                    "contiguous_gap_rule": "deleted",
                    "output_truncate_at_missing": OUTPUT_TRUNCATE_AT_MISSING,
                    "l_out_realized_min": L_OUT_REALIZED_MIN,
                    "K": f"clip(round(alpha*n_obs/{K_DIVISOR:.0f}), {K_MIN}, {K_MAX_T})",
                    "impute": list(IMPUTE) if IMPUTE else None,
                    "impute_overridden": IMPUTE != TIERS[tier].get("impute"),
                    "dual_window": list(DUAL_WINDOW) if DUAL_WINDOW else None,
                    "long_band": list(LONG_BAND) if LONG_BAND else None,
                    "long_band_note": ("L_in ~ U{LO, min(HI, n - L_out_min)}: the per-series "
                                       "cap means the realised band is data-limited "
                                       "(corpus max 2,048 points)") if LONG_BAND else None,
                    "root_seed": ROOT_SEED, "max_retries": MAX_RETRIES},
           "n_shards": len(ok), "errors": errs, "per_split": {}}
    for split in ("train", "val"):
        rs = [r for r in ok if r["split"] == split]
        if not rs:
            continue
        bi = {b: sum(r["miss_bucket_in"][b] for r in rs) for b in BUCKET_NAMES}
        n_trunc = sum(r["n_truncated"] for r in rs)
        req = sum(r["n_requested"] for r in rs)
        acc = sum(r["n_accepted"] for r in rs)
        rej = {k: sum(r["rejections"][k] for r in rs) for k in rs[0]["rejections"]}
        out["per_split"][split] = {
            "n_shards": len(rs),
            "n_series": sum(r["n_series"] for r in rs),
            "n_series_too_short": sum(r["n_series_too_short"] for r in rs),
            "n_requested": req, "n_windows": acc,
            "accept_pct": round(100.0 * acc / max(req, 1), 3),
            "rejections": rej,
            "rejection_pct": {k: round(100.0 * v / max(req, 1), 3) for k, v in rej.items()},
            "miss_bucket_in_pct": {k: round(100.0 * v / max(acc, 1), 3) for k, v in bi.items()},
            "n_truncated": n_trunc,
            "truncated_pct": round(100.0 * n_trunc / max(acc, 1), 3),
            "l_out_realized_lt10_pct": round(
                sum(r["l_out_realized_lt10_pct"] * r["n_accepted"] for r in rs) / max(acc, 1), 3),
            "n_flag_constant": sum(r["n_flag_constant"] for r in rs),
            "n_flag_std_floor": sum(r["n_flag_std_floor"] for r in rs),
            "n_impute": sum(r.get("n_impute", 0) for r in rs),
            "n_long": sum(r.get("n_long", 0) for r in rs),
            "n_long_ineligible": sum(r.get("n_long_ineligible", 0) for r in rs),
            "long_pct": round(100.0 * sum(r.get("n_long", 0) for r in rs) / max(acc, 1), 3),
            "l_in_mean": round(sum(r["l_in"]["mean"] * r["n_accepted"] for r in rs) / max(acc, 1), 2),
            "l_out_realized_mean": round(
                sum(r["l_out_realized"]["mean"] * r["n_accepted"] for r in rs) / max(acc, 1), 2),
            "l_out_sampled_mean": round(
                sum(r["l_out_sampled"]["mean"] * r["n_accepted"] for r in rs) / max(acc, 1), 2),
            "l_out_realized_min": min(r["l_out_realized"]["min"] for r in rs),
            "bytes": sum(os.path.getsize(ROOT / r["out"]) for r in rs),
            "vocab_fit_shards_included": [f"{r['corpus']}#{r['shard']}" for r in rs
                                          if r["vocab_fit_shard"]],
        }
    tot = sum(v["n_windows"] for v in out["per_split"].values())
    out["n_windows_total"] = tot
    return out


if __name__ == "__main__":
    sys.exit(main())
