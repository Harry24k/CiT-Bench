"""Single-series waveform tasks (kinds 10-20, 28, 29): captioning, periodicity, time
reversal and the spike-repair pair.

Series are SYNTHESISED, not sampled: every row draws its waveform from
`corpus.wavelib` under `SeedSequence(ROOT_SEED, (kind, shard + shard_base, i))`, so
no window manifest is needed and a shard is reproducible from its name alone.

Task roster (`--tasks`): the default is every builder except `denoising`, `noising`,
`gen_full` and `gen_waveform_only`.  The `gen_*` rows carry no input series, and the answer
of `noising` is not determined by the prompt.

Statistics quoted in a caption are RAW values at the row's own text precision
(`codec.decimals(k) = 4 - k`, see `corpus.amp`).  Under `--amp-mode legacy` (the default)
that precision is 2 decimals.

Series lengths come from a length profile (`corpus.lenprof`, `--len-profile`).

Usage:
    python3 -m corpus.generate_legacy --out-dir build/json/waveform \
        [--workers 24] [--tasks treverse ...] [--peek 2] [--len-profile v4]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from corpus import codec
from corpus import amp as AMP
from corpus import compose_align as CA
from corpus import lenprof as LP
from corpus import policy, templates as T, wavelib as WL
from corpus.text import PLACEHOLDER, index_line
from corpus.paths import ROOT

TIER = "ts_reasoning"
ROOT_SEED = 20260821
SHARD_BASE = 0
DEFAULT_JSON_DIR = ROOT / "datasets" / TIER / "v1" / "json"

KINDS = {"caption_waveform": 10, "caption_stat": 11, "caption_noise": 12,
         "caption_full": 13, "caption_composite": 14, "periodicity": 15,
         "gen_full": 16, "gen_waveform_only": 17, "treverse": 18,
         "noising": 19, "denoising": 20,
         # spike repair
         "denoise_repair": 28, "denoise_span": 29}
# Series lengths are MODULE STATE, resolved from a length profile (`corpus.lenprof`).
# `build_shard` re-applies it in every worker, so a forked or spawned process draws the
# same bands as the parent.
LEN = LP.bands(LP.LEGACY)
PERIODIC = set(WL.PERIODIC)


def apply_len_profile(name: str) -> None:
    """Resolve one length profile into this module's `LEN` table (idempotent)."""
    global LEN
    LEN = LP.bands(name)


def _num(v: float, amp: AMP.Amp):
    """Raw value -> what goes into a caption/instruction slot.

    legacy: the `float` of the 2-decimal round (formatted by `str`, e.g. `53.0`);
    logk: `codec.fmt_val`, `decimals(k) = 4 - k` with trailing zeros stripped."""
    return amp.val(v) if amp.mode == AMP.LEGACY else amp.fmt(v)


def _layout(rng) -> str:
    return "ts_first" if rng.random() < policy.TS_FIRST_P else "text_first"


def _user_with_block(instr: str, layout: str, idx_line: str | None = None) -> str:
    """-> the user turn: instruction, optional index channel, one series placeholder."""
    pre = [idx_line] if idx_line else []
    if layout == "ts_first":
        return "\n".join(pre + [PLACEHOLDER, instr])
    return "\n".join([instr] + pre + [PLACEHOLDER])


def _stats(x_all) -> dict:
    """Row `stats` block covering every series of the row (see `policy.row_stats`)."""
    return policy.row_stats(x_all)[1]


def _raw_stats_sentence(x: np.ndarray, rng, amp: AMP.Amp) -> str:
    # RAW-unit statistics, at the row's text precision.
    return CA.stat_sentence(_num(x.mean(), amp), _num(x.std(), amp),
                            _num(x.min(), amp), _num(x.max(), amp), rng)


# ---------------------------------------------------------------- builders
def build_caption_waveform(rng, amp):
    pat, noise = WL.draw_pat_noise(rng)
    n = LP.draw(rng, LEN["caption"])
    x = WL.synth(pat, noise, n, rng)
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("caption_waveform", lay, {}, rng), lay)
    return dict(user=u, asst=CA.wave_sentence(pat, rng), x_in=x, x_out=None,
                stats=st, layout=lay, meta={"pattern": pat, "noise": noise})


def build_caption_stat(rng, amp):
    # the "not constant" guard runs on the LEGACY-unit draw, before the row is rescaled
    for _ in range(20):
        pat, noise = WL.draw_pat_noise(rng)
        n = LP.draw(rng, LEN["caption"])
        x = WL.synth(pat, noise, n, rng)
        if float(x.max() - x.min()) >= 0.1:
            break
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("caption_stat", lay, {}, rng), lay)
    return dict(user=u, asst=_raw_stats_sentence(x, rng, amp), x_in=x, x_out=None,
                stats=st, layout=lay, meta={"pattern": pat, "noise": noise})


def build_caption_noise(rng, amp):
    pat, noise = WL.draw_pat_noise(rng)
    n = LP.draw(rng, LEN["caption"])
    x = WL.synth(pat, noise, n, rng)
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("caption_noise", lay, {}, rng), lay)
    return dict(user=u, asst=CA.noise_sentence(noise, rng), x_in=x, x_out=None,
                stats=st, layout=lay, meta={"pattern": pat, "noise": noise})


def _nonconstant_draw(rng):
    for _ in range(20):
        pat, noise = WL.draw_pat_noise(rng)
        n = LP.draw(rng, LEN["caption"])
        x = WL.synth(pat, noise, n, rng)
        if float(x.max() - x.min()) >= 0.1:
            return pat, noise, n, x
    raise RuntimeError("nonconstant redraw failed")


def build_caption_full(rng, amp):
    pat, noise, n, x = _nonconstant_draw(rng)
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("caption_full", lay, {}, rng), lay)
    a = " ".join([CA.wave_sentence(pat, rng), CA.noise_sentence(noise, rng),
                  _raw_stats_sentence(x, rng, amp)])
    return dict(user=u, asst=a, x_in=x, x_out=None, stats=st, layout=lay,
                meta={"pattern": pat, "noise": noise})


def build_caption_composite(rng, amp):
    noise = str(rng.choice(WL.noises()))
    n = LP.draw(rng, LEN["caption"])
    t = np.linspace(0, 1, n)
    if rng.random() < 0.5:
        m = WL.am_mod()
        sig, prm = m.generate_am(t, rng)
        x = m.apply_fluctuation(sig, noise, rng)
        struct = CA.am_sentence(int(round(prm["carrier_wavelength"] * n)),
                                int(round(prm["mod_wavelength"] * n)),
                                float(np.round(prm["mod_depth"], 2)), rng)
        kindname = "am"
    else:
        m = WL.damped_mod()
        sig, prm = m.generate_damped(t, rng)
        x = m.apply_fluctuation(sig, noise, rng)
        struct = CA.damped_sentence(int(round(prm["wavelength"] * n)),
                                    float(np.round(100 * np.exp(-prm["decay_rate"]), 1)),
                                    rng)
        kindname = "damped"
    # the composite parameters quoted in `struct` are dimensionless (wavelengths in points,
    # a modulation depth, a decay percentage), so only the stat sentence follows the scale
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("caption_composite", lay, {}, rng), lay)
    a = " ".join([struct, CA.noise_sentence(noise, rng),
                  _raw_stats_sentence(x, rng, amp)])
    return dict(user=u, asst=a, x_in=x, x_out=None, stats=st, layout=lay,
                meta={"composite": kindname, "noise": noise})


def build_periodicity(rng, amp):
    m = WL.periodic_mod()
    noise = str(rng.choice(WL.noises()))
    n = LP.draw(rng, LEN["caption"])
    t = np.linspace(0, 1, n)
    if rng.random() < 0.5:
        pat = str(rng.choice(sorted(PERIODIC)))
        sig, wl = m.PERIODIC_GENERATORS[pat](t, rng)
        x = m.apply_fluctuation(sig, noise, rng)
        period = int(round(wl * n))
    else:
        pool = sorted(set(WL.patterns()) - PERIODIC)
        if noise in ("smooth", "noisy"):
            pool = [q for q in pool if q != "constant"]
        pat = str(rng.choice(pool))
        x = WL.synth(pat, noise, n, rng)
        period = 0
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("periodicity", lay, {}, rng), lay)
    return dict(user=u, asst=CA.period_sentence(period, rng), x_in=x, x_out=None,
                stats=st, layout=lay,
                meta={"pattern": pat, "noise": noise, "period": period})


def _gen_task(rng, amp, with_noise: bool):
    if with_noise:
        pat, noise = WL.draw_pat_noise(rng)
    else:
        pat, noise = str(rng.choice(WL.patterns())), "clean"
    n = LP.draw(rng, LEN["caption"])
    x = WL.synth(pat, noise, n, rng)
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    # instruction numbers are in RAW units
    if pat == "constant":
        suffix = "" if not with_noise or noise == "clean" \
            else f" with {CA.NOISE_DESC[noise]}"
        slots = {"n": n, "v": _num(float(np.median(x)), amp), "noise_suffix": suffix}
        instr = CA.instruction("gen_constant", "text_first", slots, rng)
    else:
        slots = {"art_pattern": CA.art(pat), "n": n,
                 "vlo": _num(x.min(), amp), "vhi": _num(x.max(), amp)}
        if with_noise:
            slots["noise_clause"] = CA.NOISE_DESC[noise]
        task = "gen_full" if with_noise else "gen_waveform_only"
        instr = CA.instruction(task, "text_first", slots, rng)
    u = instr                                   # no placeholder: this task has no input series
    a = "\n".join([CA.gen_prefix(rng), PLACEHOLDER])
    return dict(user=u, asst=a, x_in=None, x_out=x, stats=st, layout="text_first",
                meta={"pattern": pat, "noise": noise})


def build_gen_full(rng, amp):
    return _gen_task(rng, amp, with_noise=True)


def build_gen_waveform_only(rng, amp):
    return _gen_task(rng, amp, with_noise=False)


def build_treverse(rng, amp):
    pat, noise = WL.draw_pat_noise(rng)
    n = LP.draw(rng, LEN["treverse"])
    x = WL.synth(pat, noise, n, rng)
    amp.fit(x); x = amp.mul(x)
    st = _stats(x)
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("treverse", lay, {}, rng), lay)
    a = "\n".join([CA.treverse_prefix(rng), PLACEHOLDER])
    return dict(user=u, asst=a, x_in=x, x_out=x[::-1].copy(), stats=st, layout=lay,
                meta={"pattern": pat, "noise": noise})


def build_noising(rng, amp):
    pat, noise = WL.draw_pat_noise(rng, noise_pool=[c for c in WL.noises() if c != "clean"])
    n = LP.draw(rng, LEN["caption"])
    clean, noisy = WL.synth_clean_and_noisy(pat, noise, n, rng)
    amp.fit(clean, noisy); clean, noisy = amp.mul(clean, noisy)
    st = _stats([clean, noisy])            # one scale over both series
    amp.check(st)
    lay = _layout(rng)
    slots = {"noise_desc": CA.NOISE_DESC[noise]}
    u = _user_with_block(CA.instruction("noising", lay, slots, rng), lay)
    a = "\n".join([CA.noising_prefix(rng), PLACEHOLDER])
    return dict(user=u, asst=a, x_in=clean, x_out=noisy, stats=st, layout=lay,
                meta={"pattern": pat, "noise": noise})


def build_denoising(rng, amp):
    pat, noise = WL.draw_pat_noise(rng, noise_pool=[c for c in WL.noises() if c != "clean"])
    n = LP.draw(rng, LEN["caption"])
    clean, noisy = WL.synth_clean_and_noisy(pat, noise, n, rng)
    amp.fit(noisy, clean); noisy, clean = amp.mul(noisy, clean)
    st = _stats([noisy, clean])
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("denoising", lay, {}, rng), lay)
    a = "\n".join([CA.denoising_prefix(rng), PLACEHOLDER])
    return dict(user=u, asst=a, x_in=noisy, x_out=clean, stats=st, layout=lay,
                meta={"pattern": pat, "noise": noise})


def build_denoise_repair(rng, amp):
    """Spike repair: the answer keeps the input's jitter VERBATIM and differs only at
    spike points, so the ground truth is deterministic."""
    pat = str(rng.choice(WL.PATTERNS))
    spk = str(rng.choice(WL.SPIKE_CLASSES))
    n = LP.draw(rng, LEN["repair"])
    inp, ans, pos, sigma = WL.synth_repair(pat, spk, n, rng)
    # the spike/jitter magnitudes inside synth_repair are legacy-unit constants, so the
    # rescale comes after the draw; sigma is a raw quantity and follows the row
    amp.fit(inp, ans); inp, ans = amp.mul(inp, ans)
    st = _stats([inp, ans])
    amp.check(st)
    lay = _layout(rng)
    u = _user_with_block(CA.instruction("denoise_repair", lay, {}, rng), lay)
    a = "\n".join([CA.repair_prefix(rng), PLACEHOLDER])
    return dict(user=u, asst=a, x_in=inp, x_out=ans, stats=st, layout=lay,
                meta={"pattern": pat, "noise": spk, "sigma": amp.val(sigma * amp.a),
                      "spike_pos": pos})


SPAN_MIN, SPAN_MAX = 8, 24   # length of the span that `denoise_span` answers


def build_denoise_span(rng, amp):
    """Span-restricted repair: output ONLY positions [a, b] (inclusive) of the repaired
    series.  At least one spike is guaranteed inside the span.  Half the rows carry an
    Index channel and give [a, b] as Index values; the other half use 1-based positions."""
    pat = str(rng.choice(WL.PATTERNS))
    spk = str(rng.choice(WL.SPIKE_CLASSES))
    with_idx = rng.random() < 0.5
    n = LP.draw(rng, LEN["repair_idx" if with_idx else "repair"])
    inp, ans, pos, sigma = WL.synth_repair(pat, spk, n, rng)
    m = int(rng.integers(SPAN_MIN, min(SPAN_MAX, n - 4) + 1))
    a0 = int(rng.integers(0, n - m + 1))
    if not any(a0 <= p < a0 + m for p in pos):
        # move one existing spike into the span (keeps totals; delta re-drawn)
        p_old = int(rng.choice(pos))
        p_new = int(rng.integers(a0, a0 + m))
        inp[p_old] = ans[p_old]
        inp[p_new] = ans[p_new] + float(rng.choice([-1.0, 1.0])) * rng.uniform(20, 35)
        pos = sorted({p for p in pos if p != p_old} | {p_new})
    amp.fit(inp, ans); inp, ans = amp.mul(inp, ans)
    st = _stats([inp, ans])
    amp.check(st)
    lay = _layout(rng)
    idx_line, idx_meta = None, None
    if with_idx:
        idx_vals, start = policy.draw_int_index(rng, n)
        idx_line = index_line(idx_vals)
        idx_meta = {"form": "int", "start": start}
        instr = CA.instruction("denoise_span_idx", lay,
                               {"a": idx_vals[a0], "b": idx_vals[a0 + m - 1]}, rng)
        a_slot, b_slot = idx_vals[a0], idx_vals[a0 + m - 1]
    else:
        instr = CA.instruction("denoise_span", lay,
                               {"a": a0 + 1, "b": a0 + m}, rng)
        a_slot, b_slot = a0 + 1, a0 + m
    u = _user_with_block(instr, lay, idx_line=idx_line)
    a = "\n".join([CA.spanrep_prefix(rng), PLACEHOLDER])
    return dict(user=u, asst=a, x_in=inp, x_out=ans[a0:a0 + m], stats=st, layout=lay,
                meta={"pattern": pat, "noise": spk, "sigma": amp.val(sigma * amp.a),
                      "spike_pos": pos, "a": a_slot, "b": b_slot,
                      "a0": a0 + 1, "span": m, "idx": idx_meta})


BUILDERS = {"caption_waveform": build_caption_waveform,
            "caption_stat": build_caption_stat,
            "caption_noise": build_caption_noise,
            "caption_full": build_caption_full,
            "caption_composite": build_caption_composite,
            "periodicity": build_periodicity,
            "gen_full": build_gen_full,
            "gen_waveform_only": build_gen_waveform_only,
            "treverse": build_treverse,
            "noising": build_noising,
            "denoising": build_denoising,
            "denoise_repair": build_denoise_repair,
            "denoise_span": build_denoise_span}
assert sorted(BUILDERS) == sorted(KINDS)


# ---------------------------------------------------------------- rows + shards
def to_row(task, shard, i, system, ex):
    st = ex["stats"]
    xs_in = [] if ex["x_in"] is None else [ex["x_in"]]
    xs_out = [] if ex["x_out"] is None else [ex["x_out"]]
    for s in xs_in + xs_out:
        z = np.asarray(s, float) / st["scale"]
        assert (np.abs(z[np.isfinite(z)]) <= 1.0 + codec.Z_TOL).all(), \
            "series escaped the row scale"
    return {"task": task, "kind": KINDS[task], "shard": shard, "i": i,
            "system": system, "user": ex["user"], "asst": ex["asst"],
            "series_in": [np.round(np.asarray(s, float), 6).tolist() for s in xs_in],
            "series_out": [np.round(np.asarray(s, float), 6).tolist() for s in xs_out],
            "stats": {"mean": int(st["mean"]), "scale": float(st["scale"])},
            "omit_stats": False, "style": None, "layout": ex["layout"],
            "answer_meta": ex["meta"]}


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
            ex = BUILDERS[task](rng, AMP.draw(amp_mode, ROOT_SEED, key))
            f.write(json.dumps(to_row(task, shard, i, T.pick_system(rng), ex)) + "\n")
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
        description="build the inherited ts_reasoning json shards")
    ap.add_argument("--tasks", nargs="*",
                    default=sorted(set(BUILDERS)
                                   - {"denoising", "noising", "gen_full",
                                      "gen_waveform_only"}))
    ap.add_argument("--n-per-task", type=int, default=100_000)
    ap.add_argument("--shard-size", type=int, default=12_500)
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
                key = (KINDS[task], 990_000, i)
                rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=key))
                ex = BUILDERS[task](rng, AMP.draw(args.amp_mode, ROOT_SEED, key))
                r = to_row(task, 0, i, T.pick_system(rng), ex)
                u, a = r["user"], r["asst"]
                for s in r["series_in"]:
                    u = u.replace(PLACEHOLDER, f"<TS {len(s)}pt>", 1)
                for s in r["series_out"]:
                    a = a.replace(PLACEHOLDER, f"<TS {len(s)}pt>", 1)
                print(f"[{task}] USER  : {u}")
                print(f"ASST  : {a}")
                print(f"stats : {r['stats']}  meta: {r['answer_meta']}")
                print("-" * 78)
        return

    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = []
    for task in args.tasks:
        n_sh = -(-args.n_per_task // args.shard_size)
        for sh in range(n_sh):
            n = min(args.shard_size, args.n_per_task - sh * args.shard_size)
            jobs.append((task, sh, n))
    print(f"{TIER}/legacy: {len(args.tasks)} tasks, {len(jobs)} shards", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_shard, t_, sh, n, args.force, args.shard_base,
                          Path(args.out_dir), args.amp_mode, args.len_profile): (t_, sh)
                for t_, sh, n in jobs}
        for j, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            done += st["n_examples"]
            print(f"  [{j}/{len(jobs)}] {st['task']}__{st['shard']:05d}: "
                  f"{st['n_examples']:,} "
                  f"{'cached' if st.get('cached') else str(st['seconds']) + 's'}",
                  flush=True)
    print(f"done: {done:,} examples in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
