"""Six event families (design doc, section 3) as operations on the usual signal.

An event is a dict: family, s (start step), sign/side, and its parameters. `extent` is the
generation-defined interval length (= ROI length); trend includes its fall-back steps.
"""
import numpy as np

NOUN = {"shift": ("level shift", "level shifts"), "trend": ("temporary drift", "temporary drifts"), "frequency": ("segment with a changed repetition interval", "segments with a changed repetition interval"),
        "point": ("single-step deviation", "single-step deviations"), "range_excursion": ("excursion", "excursions"),
        "bounding": ("capped segment", "capped segments"), "flat": ("hold", "holds")}


RECOVERY_STEPS = 6      # halving recovery: the excess halves each step for this many steps, then is gone (review of 2026-09-22)


def return_steps(D):
    return int(max(2, np.ceil(D / 2)))


def extent(ev):
    f = ev["family"]
    if f == "trend":
        return ev["D"] + ev["m"]
    if f == "point":
        return 1
    return ev["D"]


def trend_profile(ev):
    """Extra amount per step: k, 2k, ..., Dk, then equal decrements reaching zero at the m-th fall step."""
    k, D, m = ev["rate"], ev["D"], ev["m"]
    if ev.get("recovery") == "halving":
        return np.r_[k * np.arange(1, D + 1), k * D * 0.5 ** np.arange(1, m + 1)]
    return np.r_[k * np.arange(1, D + 1), k * D * (1 - np.arange(1, m + 1) / m)]


def range_profile(D):
    g = np.ones(D)
    g[0] = .5
    g[-1] = .5
    return g


def rate_multiplier(L, P, events):
    mult = np.ones(L)
    for ev in events:
        if ev["family"] == "frequency":
            mult[ev["s"]:ev["s"] + ev["D"]] = P / ev["period"]
    return mult


def apply_additive(mean, usual, centre, swing, events):
    """In place on `mean` (the usual signal on the event phase track). Returns the censor list of
    bounding events: (s, e, side, level array)."""
    censor = []
    for ev in events:
        s, f = ev["s"], ev["family"]
        if f == "trend":
            prof = trend_profile(ev)
            mean[s:s + len(prof)] += ev["sign"] * prof
        elif f == "point":
            mean[s] += ev["sign"] * ev["magnitude"]
        elif f == "shift":                                          # the whole pattern moved by a constant amount
            mean[s:s + ev["D"]] += ev["sign"] * ev["amount"]
        elif f == "range_excursion":
            D = ev["D"]
            mean[s:s + D] = usual[s:s + D] + ev["sign"] * (swing + ev["margin"]) * range_profile(D)
        elif f == "flat":
            D = ev["D"]
            anchor = centre[s] if ev.get("anchor") == "centre" else usual[s]   # v1: level relative to the centre line as of the first step
            mean[s:s + D] = anchor + ev["sign"] * ev["level"]
        elif f == "bounding":
            D = ev["D"]
            level = centre[s:s + D] + (ev["bound"] if ev["side"] == "upper" else -ev["bound"])
            censor.append((s, s + D, ev["side"], level))
    return censor


def realize(mean, censor, noise):
    y = mean + noise
    for s, e, side, level in censor:
        y[s:e] = np.minimum(y[s:e], level) if side == "upper" else np.maximum(y[s:e], level)
    return y


def clipped_fraction(usual, centre, ev):
    """Share of the usual signal inside a bounding interval that lies beyond the bound."""
    s, D = ev["s"], ev["D"]
    level = centre[s:s + D] + (ev["bound"] if ev["side"] == "upper" else -ev["bound"])
    seg = usual[s:s + D]
    return float(np.mean(seg > level) if ev["side"] == "upper" else np.mean(seg < level))


def q(x, grid):
    """Round to the display grid, never to zero."""
    v = float(np.round(x / grid) * grid)
    return v if abs(v) >= grid else float(np.sign(x) * grid or grid)
