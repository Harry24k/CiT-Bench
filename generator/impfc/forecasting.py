"""Events that persist to the end of the forecast horizon."""

import numpy as np

from .. import bases
from .config import DELAY_EFFECT, SMOOTH
from .prompts import (
    DELAY_HEADER,
    FC_ENVELOPES,
    FC_INTERVAL,
    FC_RANGE,
    FC_RATIO,
    RANGE_FRAC,
    fc_relative_position,
    word,
)
from .signals import (
    DOUBLE_MIN_W,
    align_centre_sample,
    burst_shape,
    curvature_ok,
    smooth_wave,
)


def fc_periodic(family, j, rng, bf, T, H, attempt=0):
    """The change runs from step s to the end of the forecast."""
    L = T + H
    sign = 1 if j % 2 == 0 else -1
    p = int(rng.integers(6, H // 2 + 1))
    s = T + p
    if family == "frequency":
        slow = j % 2 == 1
        P = 20 if bf == "harmonic" else int(rng.choice([12, 16] if slow else [12, 16, 20]))
        if slow:
            ratio = 2.0
        else:
            valid = [r for r in (0.5, 1 / 3, 0.25) if abs(P * r - round(P * r)) < 1e-8 and P * r >= 4]
            ratio = valid[(j // 2) % len(valid)]
    elif family == "amplitude":
        P = 18 if bf == "harmonic" else int(rng.integers(12, min(24, H - 4) + 1))
    elif family == "trend_rate":
        P = int(rng.choice([12, 16, 20]))
    else:
        P = int(rng.integers(18 if bf == "harmonic" else 12, 29))
    base = bases.sample_imp_base(bf, P, L, rng)
    if family == "amplitude" and bf in SMOOTH and not align_centre_sample(base, rng):
        return None
    S, off = bases.observed_stats(base, base["R"])
    if family != "trend_rate":
        grid = 0.08 if family in ("flat", "bounding") else 0.04 if family == "shift" else 0.02
        base["R"] *= max(grid, round(S / grid) * grid) / S  # quarter fractions exact to two decimals
        S, off = bases.observed_stats(base, base["R"])
    usual, raw_centre = bases.render_imp(base)
    centre = raw_centre + off
    censor = None
    if family == "trend_rate":
        slope_sign = (1, -1)[j % 2]
        q0 = round(slope_sign * round(float(rng.uniform(0.20, 0.40) * S / P) / 0.02) * 0.02, 2)
        if q0 == 0 or not 0.20 <= abs(q0) * P / S <= 0.40:
            return None
        base["slope"] = q0
        usual, raw_centre = bases.render_imp(base)
        centre = raw_centre + off
    if family == "amplitude":
        anchor = "centre" if bf in SMOOTH else "lower_envelope"
        origin = centre if anchor == "centre" else centre - S / 2
        starts = [t for t in range(T + 6, T + H // 2 + 1) if abs(usual[t] - origin[t]) <= 1e-7 * S]
        if not starts:
            return None
        s = int(starts[int(rng.integers(len(starts)))])
        slope, level = round(base["slope"], 2), round(float(origin[s]), 2)
        base["slope"] = slope
        base["b0"] = level - (off if anchor == "centre" else off - S / 2) - slope * (s - (L - 1) / 2)
        usual, raw_centre = bases.render_imp(base)
        centre = raw_centre + off
        origin = centre if anchor == "centre" else centre - S / 2
    elif family in ("flat", "bounding"):
        base["b0"] += round(float(centre[s]), 2) - float(centre[s])  # centre at step s exact to two decimals
        usual, raw_centre = bases.render_imp(base)
        centre = raw_centre + off
    sigma = float(rng.uniform(0.02, 0.04) * S)
    mean = usual.copy()
    head = f"From step {s} onward, "
    if family == "frequency":
        period = round(P * ratio)
        rate = np.ones(L)
        rate[s:] = P / period
        mean = bases.render_imp(base, rate)[0]
        ev = {"s": s, "period": period, "ratio": ratio, "direction": "slower" if ratio > 1 else "faster"}
        tail = "; its shape, amplitude and level will be unchanged. Its phase will continue without restarting the pattern."
        contexts = {
            1: head + f"the pattern will repeat every {period} steps" + tail,
            2: head + f"the pattern will repeat at {word(FC_RATIO, ratio)}" + tail + " " + FC_INTERVAL,
        }
    elif family == "shift":
        frac = (0.25, 0.5, 0.75)[(j // 2) % 3]
        amount = round(sign * frac * S, 2)
        mean[s:] += amount
        ev = {
            "s": s,
            "fraction": frac,
            "amount": amount,
            "sign": sign,
            "direction": "up" if sign > 0 else "down",
        }
        shifted = "upward" if sign > 0 else "downward"
        contexts = {
            1: head
            + f"the whole pattern will be shifted {shifted} by {abs(amount):.2f} units; its shape and timing will be unchanged.",
            2: head
            + f"the whole pattern will be shifted {shifted} by {word(RANGE_FRAC, frac)}; its shape and timing will be unchanged. "
            + FC_RANGE,
        }
    elif family == "flat":
        frac = (0.25, 0.5, 1.0)[(j // 2) % 3]
        level = round(float(centre[s] + sign * frac * S / 2), 2)
        mean[s:] = level
        ev = {
            "s": s,
            "fraction": frac,
            "level": level,
            "sign": sign,
            "direction": "up" if sign > 0 else "down",
        }
        contexts = {
            1: head
            + f"the underlying signal will be held at the constant value {level:.2f} instead of following its usual pattern. Noise will continue as usual.",
            2: head
            + "the underlying signal will be held at a constant level instead of following its usual pattern; noise will continue as usual. "
            f"The level will be {fc_relative_position(sign, frac, s)} and will stay fixed until the end of the forecast. "
            + FC_ENVELOPES,
        }
    elif family == "bounding":
        frac = (-0.25, 0.25, 0.5)[((j // 2) + attempt // 400) % 3]
        bound = round(float(centre[s] + sign * frac * S / 2), 2)
        censor = {"s": s, "e": L, "side": "upper" if sign > 0 else "lower", "level": bound}
        ev = {"s": s, "fraction": frac, "bound": bound, "sign": sign, "direction": censor["side"]}
        cap, beyond = ("cap", "above") if sign > 0 else ("floor", "below")
        tail = f" and will stay at that fixed value until the end of the forecast. Readings {beyond} it will be recorded as the {cap}; other readings will be unaffected."
        contexts = {
            1: head + f"a constant {cap} will be in effect. The {cap} will be at {bound:.2f} units" + tail,
            2: head
            + f"a constant {cap} will be in effect. The {cap} will be {fc_relative_position(sign, frac, s)}"
            + tail
            + " "
            + FC_ENVELOPES,
        }
    elif family == "amplitude":
        factor = (0.5, 1.5)[j % 2]
        mean[s:] = origin[s:] + factor * (usual[s:] - origin[s:])
        ev = {
            "s": s,
            "factor": factor,
            "anchor": anchor,
            "level": level,
            "slope": slope,
            "direction": "reduced" if factor < 1 else "increased",
        }
        if slope == 0:
            where, drift = f"the fixed level {level:.2f} units", ""
        else:
            where = "a baseline"
            drift = (
                f" The baseline will be {level:.2f} units at step {s} and will {'increase' if slope > 0 else 'decrease'} "
                f"by {abs(slope):.2f} units per step."
            )
        name = "centre line" if anchor == "centre" else "lower envelope"
        action = "halved" if factor == 0.5 else "increased to one and a half times their usual size"
        contexts = {
            1: head
            + f"the underlying pattern's deviations from {where} will be multiplied by {factor:g}."
            + drift
            + " Each value will remain on the same side of this baseline. The pattern's timing and background noise will remain unchanged.",
            2: head
            + f"the underlying pattern's deviations from its {name} will be {action}. Its {name} and timing will remain unchanged, "
            "and background noise will continue as usual. " + FC_ENVELOPES,
        }
    else:  # trend_rate
        factor = (0.5, 2.0, -1.0)[(j // 2) % 3]
        new = round(q0 * factor, 2)
        mean += (new - q0) * np.clip(np.arange(L) - s + 1, 0, None)
        ev = {
            "s": s,
            "usual_slope": q0,
            "slope": new,
            "factor": factor,
            "direction": "opposite" if factor < 0 else ("steeper" if factor > 1 else "flatter"),
        }
        if factor == -1:
            action = f"move in the opposite direction at the same rate magnitude as its linear trend over observed steps 0 through {T - 1}"
        else:
            action = f"continue in the same direction at {'twice' if factor == 2 else 'half'} the rate of its linear trend over observed steps 0 through {T - 1}"
        tail = (
            f". This rate applies starting with the transition from step {s - 1} to step {s}. "
            "The repeating fluctuations keep their usual shape, size and timing. "
            "The trend is the linear movement of the underlying centre line, separate from periodic fluctuations and background noise."
        )
        contexts = {
            1: head
            + f"the underlying centre line will {'increase' if new > 0 else 'decrease'} by {abs(new):.2f} units per step"
            + tail,
            2: head + "the underlying centre line will " + action + tail,
        }
        if abs(q0) * P < 4 * sigma:
            return None
    return {
        "P": P,
        "S": S,
        "sigma": sigma,
        "L": L,
        "s": s,
        "base": base,
        "usual": usual,
        "centre": centre,
        "mean": mean,
        "event": ev,
        "contexts": contexts,
        "censor": censor,
    }


def fc_self(j, rng, T, H):
    """History with irregular bursts; from step s the series replays its course from the start of an earlier burst.
    The referenced burst has two peaks in every other pair of scenes."""
    which = ("first", "second")[j % 2]
    ref_kind = "double" if (j // 2) % 2 == 1 else "single"
    k_ref = 0 if which == "first" else 1
    L = T + H
    p = int(rng.integers(6, H // 2 + 1))
    s = T + p
    n = L - s
    R, quiet = float(10 ** rng.uniform(1, 2)), float(rng.uniform(-50, 150))
    bursts, t = [], int(rng.integers(4, 17))
    while True:
        w = int(rng.integers(DOUBLE_MIN_W if (len(bursts) == k_ref and ref_kind == "double") else 8, 19))
        if t + w + 6 > T:
            break
        unit, kind = burst_shape(w, rng, ref_kind if len(bursts) == k_ref else None)
        bursts.append({"start": t, "shape": unit * rng.uniform(0.45, 1.0) * R, "kind": kind})
        t += w + int(rng.integers(8, 29))
    if len(bursts) < 4:
        return None
    gaps_between = np.diff([b["start"] for b in bursts])
    if gaps_between.max() - gaps_between.min() < 6:
        return None
    usual = np.full(L, quiet)
    for b in bursts:
        usual[b["start"] : b["start"] + len(b["shape"])] += b["shape"]
    src = bursts[k_ref]
    a = src["start"]
    if a + n > T:
        return None
    S = float(np.ptp(usual[:T]))
    mean = usual.copy()
    mean[s:] = usual[a : a + n]
    sigma = float(rng.uniform(0.02, 0.04) * S)
    alternatives = []
    for b in bursts:
        if b is src or b["start"] + n > T:
            continue
        alt = mean.copy()
        alt[s:] = usual[b["start"] : b["start"] + n]
        alternatives.append(alt)
    ev = {
        "s": s,
        "source_start": a,
        "which": which,
        "source_kind": src["kind"],
        "bursts": [[b["start"], len(b["shape"]), b["kind"]] for b in bursts],
        "quiet": quiet,
    }
    tail = "; noise will continue as usual."
    contexts = {
        1: f"From step {s} onward, the series will repeat the pattern it showed from step {a} onward" + tail,
        2: f"From step {s} onward, the series will repeat the pattern it showed from the start of its {which} burst onward"
        + tail,
    }
    return {
        "P": None,
        "S": S,
        "sigma": sigma,
        "L": L,
        "s": s,
        "base": {"quiet": quiet, "R": R},
        "usual": usual,
        "centre": None,
        "mean": mean,
        "event": ev,
        "contexts": contexts,
        "censor": None,
        "alternatives": alternatives,
    }


def fc_delay(j, rng, T, H):
    """Y follows X with delay d0 over the history; from step s the delay is d0 / 2 or 2 d0 to the end.
    X is observed from step H through the last forecast step, so the answer is in X for either direction."""
    longer = j % 2 == 1
    L = T + H
    d0 = int(rng.choice([6, 8, 10, 12, 14, 16]))
    d = 2 * d0 if longer else d0 // 2
    off = 2 * max(d0, d) + 16
    R, level = float(10 ** rng.uniform(1, 2)), float(rng.uniform(-50, 150))
    unit, scale = smooth_wave(L + off, rng)
    xw = level + R * unit

    def X(t):
        return xw[np.asarray(t) + off]

    t_all = np.arange(L)
    usual = X(t_all - d0)
    S = float(np.ptp(usual[:T]))
    limit = float(np.percentile(np.abs(np.diff(xw, 2)), 90))
    cands = []
    for p in range(6, H // 2 + 1):
        s = T + p
        y = X(t_all - np.where(t_all >= s, d, d0))
        if curvature_ok(y, (s,), limit) and np.mean(np.abs(y[s:] - usual[s:])) >= DELAY_EFFECT * S:
            cands.append(s)
    if not cands:
        return None
    s = cands[int(rng.integers(len(cands)))]
    mean = X(t_all - np.where(t_all >= s, d, d0))
    sigma = float(rng.uniform(0.02, 0.04) * S)
    tx = np.arange(H, L)
    x_obs = X(tx) + rng.normal(0, sigma, len(tx))
    ev = {
        "s": s,
        "d0": d0,
        "d": d,
        "direction": "longer" if longer else "shorter",
        "source_start": s - d,
        "x_first": int(tx[0]),
        "wave_scale": scale,
        "joint_curvature": max(abs(mean[t + 1] - 2 * mean[t] + mean[t - 1]) for t in (s - 1, s)),
        "curvature_limit": limit,
    }
    tail = "; noise will continue as usual."
    contexts = {
        1: DELAY_HEADER
        + f"\nFrom step {s} onward, the delay will be {d} steps: series Y will repeat what series X did from step {s - d} onward"
        + tail,
        2: DELAY_HEADER
        + f"\nFrom step {s} onward, the delay will be {'twice' if longer else 'half'} its usual value"
        + tail,
    }
    return {
        "P": None,
        "S": S,
        "sigma": sigma,
        "L": L,
        "s": s,
        "base": {"level": level, "R": R, "wave": xw.tolist(), "offset": off},
        "usual": usual,
        "centre": None,
        "mean": mean,
        "event": ev,
        "contexts": contexts,
        "censor": None,
        "x_observed": x_obs,
        "x_index": tx,
    }
