"""Transform the periodic signal and realize noisy observations."""

import numpy as np


def make_event(family, side, s, params):
    ev = dict(family=family, s=int(s), **params)
    if side:
        ev["side"] = side
    ev["extent"] = ev["D"]
    return ev


def rate_multiplier(L, P, events):
    mult = np.ones(L)
    for ev in events:
        if ev["family"] == "frequency":
            mult[ev["s"] : ev["s"] + ev["D"]] = P / ev["period"]
    return mult


def apply_additive(mean, usual, centre, swing, events):
    """In place on `mean` (the usual signal on the event phase track). Returns the censor list of
    bounding events: (s, e, side, level array)."""
    censor = []
    for ev in events:
        s, f = ev["s"], ev["family"]
        if f == "shift":  # the whole pattern moved by a constant amount
            mean[s : s + ev["D"]] += ev["sign"] * ev["amount"]
        elif f == "flat":
            D = ev["D"]
            anchor = (
                centre[s] if ev.get("anchor") == "centre" else usual[s]
            )  # v1: level relative to the centre line as of the first step
            mean[s : s + D] = anchor + ev["sign"] * ev["level"]
        elif f == "bounding":
            D = ev["D"]
            level = centre[s : s + D] + (ev["bound"] if ev["side"] == "upper" else -ev["bound"])
            censor.append((s, s + D, ev["side"], level))
    return censor


def realize(mean, censor, noise):
    y = mean + noise
    for s, e, side, level in censor:
        y[s:e] = np.minimum(y[s:e], level) if side == "upper" else np.maximum(y[s:e], level)
    return y
