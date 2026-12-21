"""Events within the missing block."""

import numpy as np

from .. import bases, util
from .config import DELAY_EFFECT, IMP_L, SMOOTH
from .prompts import (
    AMP_RANGE,
    DELAY_HEADER,
    IMP_AMP_DEF,
    IMP_DEF,
    LEVEL_FRAC,
    PERIOD_RATIO,
    RANGE_FRAC,
    number,
    word,
)
from .signals import (
    DOUBLE_MIN_W,
    align_centre_sample,
    burst_shape,
    curvature_ok,
    q,
    smooth_wave,
)


def imp_layout(rng, P, W, D):
    """Layout: lead >= 1.5 cycles, tail >= 1 cycle, >= 2 usual steps on either side of the interval."""
    lead, tail = int(np.ceil(1.5 * P)) + int(rng.integers(2, 7)), P + int(rng.integers(2, 7))
    L = int(rng.integers(max(lead + W + tail, IMP_L[0], 4 * W), IMP_L[1] + 1))
    gs = int(rng.integers(lead, L - tail - W + 1))
    s = gs + int(rng.integers(2, W - D - 1))
    return L, gs, s


def imp_probe(rng, bf, P):
    probe = bases.sample_imp_base(bf, P, IMP_L[1], rng)
    S, c_off = bases.observed_stats(probe, probe["R"])
    sigma = float(rng.uniform(0.02, 0.04) * S)
    return probe, S, c_off, sigma


def imp_render(probe, L, c_off, rate=None):
    base = dict(probe, L=L, slope=probe["slope"] * (IMP_L[1] - 1) / (L - 1))
    usual, centre = bases.render_imp(base)
    mean = bases.render_imp(base, rate)[0] if rate is not None else usual.copy()
    return base, usual, centre + c_off, mean


def imp_periodic(family, j, rng, bf, W, attempt=0):
    """One scene (shift / flat / bounding / amplitude / frequency) with a single condition."""
    sign = (1, -1)[j % 2]
    if family == "frequency":
        slow = j % 2 == 1
        if bf == "harmonic":
            P = 20
        elif slow:
            P = 12 if W == 32 else int(rng.choice([16, 20]))
        else:
            P = int(rng.choice([12, 16, 20]))
        if slow:
            ratio, D = 2.0, 2 * P
        else:
            valid = [r for r in (0.5, 1 / 3, 0.25) if abs(r * P - round(r * P)) < 1e-9 and round(r * P) >= 4]
            ratio, D = valid[(j // 2) % len(valid)], P
        if D > W - 4:
            return None
        probe, S, c_off, sigma = imp_probe(rng, bf, P)
        L, gs, s = imp_layout(rng, P, W, D)
        period = round(P * ratio)
        rate = np.ones(L)
        rate[s : s + D] = P / period
        base, usual, centre, mean = imp_render(probe, L, c_off, rate)
        ev = {"s": s, "D": D, "period": period, "ratio": ratio, "direction": "slower" if slow else "faster"}
        head = f"From step {s} through step {s + D - 1}, the pattern repeated "
        tail = "; its shape, amplitude and level were unchanged, and it was not reset at either end."
        contexts = {
            1: head + f"every {period} steps instead of at its usual interval" + tail,
            2: head + f"at {word(PERIOD_RATIO, ratio)}" + tail + " " + IMP_DEF["interval"],
        }
        return {
            "P": P,
            "S": S,
            "sigma": sigma,
            "L": L,
            "gs": gs,
            "s": s,
            "D": D,
            "base": base,
            "usual": usual,
            "centre": centre,
            "mean": mean,
            "event": ev,
            "contexts": contexts,
            "censor": None,
        }
    if family == "amplitude":
        anchor = "centre" if bf in SMOOTH else "lower_envelope"
        hi = min(24, W - 4)
        P = 18 if bf == "harmonic" else int(rng.integers(12, hi + 1))
        probe = bases.sample_imp_base(bf, P, IMP_L[1], rng)
        if anchor == "centre" and not align_centre_sample(probe, rng):
            return None
        S0, _ = bases.observed_stats(probe, probe["R"])
        sigma = float(rng.uniform(0.02, 0.04) * S0)
        grid = 10.0 ** -util.decimals_for(sigma)
        unit = 2 * grid  # factor x usual range lands on the display grid
        probe["R"] *= (unit * max(1, round(S0 / unit))) / S0
        S, c_off = bases.observed_stats(probe, probe["R"])
        D = P
        lead, tail = int(np.ceil(1.5 * P)) + int(rng.integers(2, 7)), P + int(rng.integers(2, 7))
        L = int(rng.integers(max(lead + W + tail, IMP_L[0], 4 * W), IMP_L[1] + 1))
        gs = int(rng.integers(lead, L - tail - W + 1))
        base, usual, centre, _ = imp_render(probe, L, c_off)
        origin = centre if anchor == "centre" else centre - S / 2
        starts = [t for t in range(gs + 2, gs + W - D - 1) if abs(usual[t] - origin[t]) <= 1e-7 * S]
        if not starts:
            return None
        s = starts[int(rng.integers(len(starts)))]
        factor = (0.5, 1.5)[j % 2]
        # Anchor the baseline to two decimals: level at s and slope per step are exact.
        slope, level = round(float(base["slope"]), 2), round(float(origin[s]), 2)
        offset = c_off - (S / 2 if anchor != "centre" else 0)
        base["slope"] = slope
        base["b0"] = level - offset - slope * (s - (L - 1) / 2)
        usual, centre = bases.render_imp(base)
        centre = centre + c_off
        origin = centre if anchor == "centre" else centre - S / 2
        if not np.allclose(usual[[s, s + D]], origin[[s, s + D]], rtol=0, atol=1e-7 * S):
            return None
        mean = usual.copy()
        mean[s : s + D] = origin[s : s + D] + factor * (usual[s : s + D] - origin[s : s + D])
        ev = {
            "s": s,
            "D": D,
            "factor": factor,
            "anchor": anchor,
            "level": level,
            "slope": slope,
            "direction": "reduced" if factor < 1 else "increased",
        }
        head = f"From step {s} through step {s + D - 1}, "
        if slope == 0:
            rule = f"scale the underlying pattern's deviations from the fixed level {level:.2f} units by a factor of {number(factor)}. "
        else:
            rule = (
                f"scale the underlying pattern's deviations from a baseline by a factor of {number(factor)}. "
                f"The baseline is {level:.2f} units at step {s} and {'increases' if slope > 0 else 'decreases'} by "
                f"{abs(slope):.2f} units per step. "
            )
        amount = word(AMP_RANGE, factor)
        if anchor == "centre":
            rel = (
                head
                + "the pattern's deviations from its centre line were scaled by one common factor, so that over that interval "
                f"the distance between its upper and lower envelopes became {amount}; its centre line, shape and timing were unchanged."
            )
        else:
            rel = (
                head
                + "the pattern's heights above its lower envelope were scaled by one common factor, so that over that interval "
                f"the distance between its upper and lower envelopes became {amount}; its lower envelope, shape and timing were unchanged."
            )
        contexts = {
            1: head
            + rule
            + "Keep each value on the same side of this baseline. The pattern's timing and background noise were unchanged.",
            2: rel + " " + IMP_AMP_DEF,
        }
        return {
            "P": P,
            "S": S,
            "sigma": sigma,
            "L": L,
            "gs": gs,
            "s": s,
            "D": D,
            "base": base,
            "usual": usual,
            "centre": centre,
            "mean": mean,
            "event": ev,
            "contexts": contexts,
            "censor": None,
        }
    # shift / flat / bounding
    P = int(rng.integers(12, 29))
    if bf == "harmonic":
        P = max(P, 18)
    probe, S, c_off, sigma = imp_probe(rng, bf, P)
    d = util.decimals_for(sigma)
    grid = 10.0**-d
    D = {
        "shift": lambda: int(rng.integers(10, 17)),
        "flat": lambda: int(rng.integers(8, 17)),
        "bounding": lambda: int(rng.integers(max(8, int(0.6 * P)), min(P, 20) + 1)),
    }[family]()
    if D > W - 4:
        return None
    L, gs, s = imp_layout(rng, P, W, D)
    base, usual, centre, mean = imp_render(probe, L, c_off)
    head = f"From step {s} through step {s + D - 1}, "
    censor = None
    if family == "shift":
        frac = (0.25, 0.5, 0.75)[(j // 2) % 3]
        amount = q(frac * S, grid)
        mean[s : s + D] += sign * amount
        ev = {
            "s": s,
            "D": D,
            "fraction": frac,
            "amount": amount,
            "sign": sign,
            "direction": "up" if sign > 0 else "down",
        }
        shifted = "upward" if sign > 0 else "downward"
        contexts = {
            1: head
            + f"the whole pattern was shifted {shifted} by {amount:.{d}f} units; its shape and timing were unchanged.",
            2: head
            + f"the whole pattern was shifted {shifted} by {word(RANGE_FRAC, frac)}; its shape and timing were unchanged. "
            + IMP_DEF["range"],
        }
    elif family == "flat":
        frac = (0.25, 0.5, 1.0)[(j // 2) % 3]
        level = round(float(centre[s] + sign * frac * S / 2), 2)
        mean[s : s + D] = level
        ev = {
            "s": s,
            "D": D,
            "fraction": frac,
            "level": level,
            "sign": sign,
            "direction": "up" if sign > 0 else "down",
        }
        contexts = {
            1: head
            + f"the underlying signal was held at the constant value {level:.2f} instead of following its usual pattern. Noise continued as usual.",
            2: head
            + "the signal was held at a constant level instead of following its usual pattern; noise continued as usual. "
            f"The level was {word(LEVEL_FRAC, sign * frac)} as of step {s}. " + IMP_DEF["centre"],
        }
    else:
        side = ("upper", "lower")[j % 2]
        frac = (0.25, 0.5, -0.25, -0.5)[((j // 2) + attempt // 400) % 4]
        upper = side == "upper"
        bound = round(float(centre[s] + (1 if upper else -1) * frac * S / 2), 2)
        censor = {"s": s, "e": s + D, "side": side, "level": bound}
        ev = {"s": s, "D": D, "fraction": frac, "bound": bound, "side": side, "direction": side}
        cap, beyond = ("cap", "above") if upper else ("floor", "below")
        tail = f" and stayed at that fixed value throughout the interval. Readings {beyond} it were recorded as the {cap}; other readings were unaffected."
        contexts = {
            1: head + f"a constant {cap} was in effect. The {cap} was at {bound:.2f} units" + tail,
            2: head
            + f"a constant {cap} was in effect. The {cap} was {word(LEVEL_FRAC, frac if upper else -frac)} as of step {s}"
            + tail
            + " "
            + IMP_DEF["centre"],
        }
    return {
        "P": P,
        "S": S,
        "sigma": sigma,
        "L": L,
        "gs": gs,
        "s": s,
        "D": D,
        "base": base,
        "usual": usual,
        "centre": centre,
        "mean": mean,
        "event": ev,
        "contexts": contexts,
        "censor": censor,
    }


def imp_self(j, rng, W):
    """Quiet level with irregular bursts; the interval inside the missing block repeats the first or second burst.
    The referenced burst has two peaks in every other pair of scenes; the other of first / second has the same width."""
    which = ("first", "second")[j % 2]
    ref_kind = "double" if (j // 2) % 2 == 1 else "single"
    R, quiet = float(10 ** rng.uniform(1, 2)), float(rng.uniform(-50, 150))
    lo, hi = {24: (8, 15), 32: (10, 19), 48: (12, 25)}[W]
    if ref_kind == "double":
        lo = max(lo, DOUBLE_MIN_W)
    w_ref = int(rng.integers(lo, hi))
    k_ref = 0 if which == "first" else 1
    bursts, t = [], int(rng.integers(4, 17))
    for k in range(2 + int(rng.integers(0, 3))):
        w = w_ref if k < 2 else int(rng.integers(8, 19))
        unit, kind = burst_shape(w, rng, ref_kind if k == k_ref else None)
        bursts.append({"start": t, "shape": unit * rng.uniform(0.45, 1.0) * R, "kind": kind})
        t += w + int(rng.integers(8, 29))
    gs = t + int(rng.integers(0, 12))
    ge = gs + W
    r0 = gs + int(rng.integers(2, W - w_ref - 1))
    t = ge + int(rng.integers(8, 21))
    for k in range(int(rng.integers(0, 3))):
        w = int(rng.integers(8, 19))
        unit, kind = burst_shape(w, rng)
        bursts.append({"start": t, "shape": unit * rng.uniform(0.45, 1.0) * R, "kind": kind})
        t += w + int(rng.integers(8, 29))
    while t + 4 < IMP_L[0]:
        w = int(rng.integers(8, 19))
        unit, kind = burst_shape(w, rng)
        bursts.append({"start": t, "shape": unit * rng.uniform(0.45, 1.0) * R, "kind": kind})
        t += w + int(rng.integers(8, 29))
    L = t + int(rng.integers(4, 17))
    if L > IMP_L[1]:
        return None
    starts = [b["start"] for b in bursts]
    gaps_between = np.diff(starts)
    if gaps_between.max() - gaps_between.min() < 6:  # no near-regular spacing
        return None
    usual = np.full(L, quiet)
    for b in bursts:
        usual[b["start"] : b["start"] + len(b["shape"])] += b["shape"]
    src = bursts[k_ref]
    a0 = src["start"]
    mean = usual.copy()
    mean[r0 : r0 + w_ref] = quiet + src["shape"]
    S = float(np.ptp(usual))
    sigma = float(rng.uniform(0.02, 0.04) * S)
    # Copying any other burst instead (the same number of steps from its start) must be clearly worse: build.py
    # scores these alternatives against the truth and rejects the scene otherwise.
    alternatives = []
    for b in bursts:
        b0 = b["start"]
        if b is src or not (b0 + w_ref <= gs or b0 >= ge) or b0 + w_ref > L:
            continue
        alt = mean.copy()
        alt[r0 : r0 + w_ref] = usual[b0 : b0 + w_ref]
        alternatives.append(alt)
    r1 = r0 + w_ref - 1
    ev = {
        "s": r0,
        "D": w_ref,
        "source": [a0, a0 + w_ref - 1],
        "which": which,
        "source_kind": src["kind"],
        "bursts": [[b["start"], len(b["shape"]), b["kind"]] for b in bursts],
        "quiet": quiet,
    }
    tail = "; noise continued as usual."
    contexts = {
        1: f"From step {r0} through step {r1}, the series repeated the pattern it showed from step {a0} through step {a0 + w_ref - 1}"
        + tail,
        2: f"From step {r0} through step {r1}, the series repeated the pattern of its {which} burst" + tail,
    }
    return {
        "P": None,
        "S": S,
        "sigma": sigma,
        "L": L,
        "gs": gs,
        "s": r0,
        "D": w_ref,
        "base": {"quiet": quiet, "R": R},
        "usual": usual,
        "centre": None,
        "mean": mean,
        "event": ev,
        "contexts": contexts,
        "censor": None,
        "alternatives": alternatives,
    }


def imp_delay(j, rng, W):
    """Two series on an irregular wave. Y follows X with delay d0; inside the interval the delay is d0 / 2 or 2 d0."""
    longer = j % 2 == 1
    d0 = int(rng.choice([6, 8, 10, 12, 14, 16]))
    d = 2 * d0 if longer else d0 // 2
    L = int(rng.integers(IMP_L[0], IMP_L[1] + 1))
    off = 2 * max(d0, d) + 16
    R, level = float(10 ** rng.uniform(1, 2)), float(rng.uniform(-50, 150))
    unit, scale = smooth_wave(L + off, rng)
    xw = level + R * unit

    def X(t):
        return xw[np.asarray(t) + off]

    t_all = np.arange(L)
    usual = X(t_all - d0)
    lead = max(40, 3 * d0 + 10)
    gs = int(rng.integers(lead, L - 16 - W + 1))
    ge = gs + W
    limit = float(np.percentile(np.abs(np.diff(xw, 2)), 90))
    observed = np.ones(L, bool)
    observed[gs:ge] = False
    S = float(np.ptp(usual[observed]))
    lo = max(8, int(np.ceil(0.25 * W)))
    cands = []
    for r0 in range(gs + 2, ge - 2 - lo + 1):
        for length in range(lo, min(W - 4, ge - 2 - r0) + 1):
            r1 = r0 + length - 1
            delay = np.full(L, d0)
            delay[r0 : r1 + 1] = d
            y = X(t_all - delay)
            if not curvature_ok(y, (r0, r1 + 1), limit):
                continue
            if np.mean(np.abs(y[r0 : r1 + 1] - usual[r0 : r1 + 1])) < DELAY_EFFECT * S:
                continue
            cands.append((r0, r1))
    if not cands:
        return None
    r0, r1 = cands[int(rng.integers(len(cands)))]
    joints = (r0, r1 + 1)
    delay = np.full(L, d0)
    delay[r0 : r1 + 1] = d
    mean = X(t_all - delay)
    sigma = float(rng.uniform(0.02, 0.04) * S)
    x_obs = X(t_all) + rng.normal(0, sigma, L)
    ev = {
        "s": r0,
        "D": r1 - r0 + 1,
        "d0": d0,
        "d": d,
        "direction": "longer" if longer else "shorter",
        "source": [r0 - d, r1 - d],
        "wave_scale": scale,
        "joint_curvature": max(
            abs(mean[t + 1] - 2 * mean[t] + mean[t - 1]) for j_ in joints for t in (j_ - 1, j_)
        ),
        "curvature_limit": limit,
    }
    tail = "; noise continued as usual."
    contexts = {
        1: DELAY_HEADER
        + f"\nFrom step {r0} through step {r1}, the delay was {d} steps: series Y repeated what series X did "
        f"from step {r0 - d} through step {r1 - d}" + tail,
        2: DELAY_HEADER
        + f"\nFrom step {r0} through step {r1}, the delay was {'twice' if longer else 'half'} its usual value"
        + tail,
    }
    return {
        "P": None,
        "S": S,
        "sigma": sigma,
        "L": L,
        "gs": gs,
        "s": r0,
        "D": r1 - r0 + 1,
        "base": {"level": level, "R": R, "wave": xw.tolist(), "offset": off},
        "usual": usual,
        "centre": None,
        "mean": mean,
        "event": ev,
        "contexts": contexts,
        "censor": None,
        "x_observed": x_obs,
    }
