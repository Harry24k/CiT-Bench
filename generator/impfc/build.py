"""Allocate scenes, enforce quality checks and produce paired levels."""

import numpy as np

from .. import util
from ..release import request
from .config import (
    BASES,
    GAPS,
    HISTORY,
    HORIZONS,
    MAX_ATTEMPTS,
    MIN_EFFECT_SIGMA,
    QUOTAS,
    VERSION,
    axis_of,
)
from .forecasting import fc_delay, fc_periodic, fc_self
from .imputation import imp_delay, imp_periodic, imp_self
from .prompts import fc_prompt, imp_prompt
from .signals import rng_for


def realize(mean, noise, censor):
    y = mean + noise
    if censor:
        s, e = censor["s"], censor["e"]
        y[s:e] = (np.minimum if censor["side"] == "upper" else np.maximum)(y[s:e], censor["level"])
    return y


def effect_ok(sc, noise, lo, hi):
    """The change must move the interval away from the usual signal (after censoring for bounding)."""
    sigma = sc["sigma"]
    if sc["censor"]:
        clipped = realize(sc["mean"], noise, sc["censor"])[lo:hi]
        free = (sc["usual"] + noise)[lo:hi]
        n_clip = int(np.sum(np.abs(clipped - free) > 1e-12))
        sc["quality"] = {
            "clipped": n_clip,
            "unclipped": (hi - lo) - n_clip,
            "effect_sigma": float(np.mean(np.abs(clipped - free)) / sigma),
        }
        return n_clip >= 4 and (hi - lo) - n_clip >= 3 and sc["quality"]["effect_sigma"] >= MIN_EFFECT_SIGMA
    sc["quality"] = {"effect_sigma": float(np.mean(np.abs(sc["mean"][lo:hi] - sc["usual"][lo:hi])) / sigma)}
    return sc["quality"]["effect_sigma"] >= MIN_EFFECT_SIGMA


def draw_scores(task, sc, noise, rng, means):
    """RCRPS of 25 draws around each mean (the first is the oracle and keeps the censoring), with the package's
    scoring: fair CRPS, the interval and the remaining target steps weighted 1/2 each, 1 / observed range."""
    y = realize(sc["mean"], noise, sc["censor"])
    if task == "imp":
        lo, hi = sc["gs"], sc["gs"] + sc["slot"]["gap"]
        observed = np.r_[y[:lo], y[hi:]]
    else:
        lo, hi = sc["slot"]["history_length"], sc["L"]
        observed = y[:lo]
    rho = 1.0 / float(np.ptp(observed))
    roi = (np.arange(lo, hi) >= sc["s"]) & (np.arange(lo, hi) < (sc["s"] + sc["D"] if task == "imp" else hi))
    truth = y[lo:hi]
    n = 25
    w = 2 * np.arange(1, n + 1) - n - 1
    out = []
    for i, mean in enumerate(means):
        x = mean[None, lo:hi] + rng.normal(0, sc["sigma"], (n, hi - lo))
        censor = sc["censor"] if i == 0 else None
        if censor:
            a, b = censor["s"] - lo, censor["e"] - lo
            x[:, a:b] = (np.minimum if censor["side"] == "upper" else np.maximum)(x[:, a:b], censor["level"])
        crps = np.abs(x - truth).mean(axis=0) - (np.sort(x, axis=0) * w[:, None]).sum(axis=0) / (n * (n - 1))
        out.append(float(rho * (crps[roi].mean() + crps[~roi].mean()) / 2))
    return out


def clearly_worse(score, oracle):
    """Margins over validate.py (0.005, 2x) against sampling noise."""
    return score - oracle >= 0.006 and score >= 2.2 * oracle


def schedule(task, family, j):
    """Balanced layout slots from the scene index: gap (IMP) or history / horizon (FC), and the base family."""
    fi = list(QUOTAS[task]).index(family)
    if family == "trend_rate":
        bf = [b for b in BASES if b != "trend_sine"][(j + fi) % 6]
    elif family in ("self_repetition", "delay"):
        bf = "burst" if family == "self_repetition" else "wave"
    else:
        bf = BASES[(j + fi) % len(BASES)]
    if task == "imp":
        return {"base_family": bf, "gap": imp_frequency_gap(j, bf) if family == "frequency" else GAPS[j % 3]}
    # direction / first-second / shorter-longer follow j % 2, so history and horizon use other index digits
    return {"base_family": bf, "history_length": HISTORY[(j // 2) % 2], "horizon": HORIZONS[j % 3]}


def imp_frequency_gap(j, bf):
    """Faster scenes (even j) take most 24-step blocks; slower ones need 32 (P = 12) or 48; slow harmonic needs 48."""
    if j % 2 == 0:
        k = j // 2
        return 48 if k in (5, 11) else 32 if k in (3, 8, 13) else 24
    k = j // 2
    if bf == "harmonic":
        return 48
    return 32 if k % 2 == 0 else 48


def build_scene(task, family, j):
    sid = f"{task}_{family}_{j:03d}"
    slot = schedule(task, family, j)
    for attempt in range(MAX_ATTEMPTS):
        rng = rng_for(task, sid, attempt)
        if task == "imp":
            W = slot["gap"]
            if family == "self_repetition":
                sc = imp_self(j, rng, W)
            elif family == "delay":
                sc = imp_delay(j, rng, W)
            else:
                sc = imp_periodic(family, j, rng, slot["base_family"], W, attempt)
        else:
            T, H = slot["history_length"], slot["horizon"]
            if family == "self_repetition":
                sc = fc_self(j, rng, T, H)
            elif family == "delay":
                sc = fc_delay(j, rng, T, H)
            else:
                sc = fc_periodic(family, j, rng, slot["base_family"], T, H, attempt)
        if sc is None:
            continue
        noise = rng.normal(0, sc["sigma"], sc["L"])
        lo, hi = (sc["s"], sc["s"] + sc["D"]) if task == "imp" else (sc["s"], sc["L"])
        if not effect_ok(sc, noise, lo, hi):
            continue
        sc.update(noise=noise, attempt=attempt, slot=slot)
        # Ignoring the context, or (self-repetition) copying any other burst, must be clearly worse than the answer.
        scores = draw_scores(
            task,
            sc,
            noise,
            rng_for(task, sid, f"gain{attempt}"),
            [sc["mean"], sc["usual"], *sc.get("alternatives", [])],
        )
        oracle, ignore, alts = scores[0], scores[1], scores[2:]
        if not clearly_worse(ignore, oracle) or not all(clearly_worse(a, oracle) for a in alts):
            continue
        sc["quality"].update(
            context_gain=ignore - oracle,
            context_ratio=ignore / oracle,
            wrong_copy_ratio=min(alts) / oracle if alts else None,
        )
        return sid, sc
    raise RuntimeError(f"no layout for {sid} ({slot})")


def rows_for(task, family, j):
    sid, sc = build_scene(task, family, j)
    slot, ev, sigma = sc["slot"], sc["event"], sc["sigma"]
    d = util.decimals_for(sigma)
    y = realize(sc["mean"], sc["noise"], sc["censor"])
    usual_truth = sc["usual"] + sc["noise"]
    tags = {
        "task": task,
        "axis": axis_of(family),
        "requirement": family,
        "base_family": slot["base_family"],
        "usual_period": sc["P"],
        "direction": ev.get("direction") or ev.get("which"),
        "effect_sigma": round(sc["quality"]["effect_sigma"], 3),
        "generation_attempt": sc["attempt"],
    }
    if task == "imp":
        gs, ge = sc["gs"], sc["gs"] + slot["gap"]
        observed = np.ones(sc["L"], bool)
        observed[gs:ge] = False
        if not np.allclose(y[observed], usual_truth[observed]):
            raise RuntimeError(f"{sid}: the change leaks outside the missing block")
        values = [round(float(v), d) if o else None for v, o in zip(y, observed)]
        roi = np.zeros(ge - gs, bool)
        roi[sc["s"] - gs : sc["s"] - gs + sc["D"]] = True
        target = slice(gs, ge)
        inp = {"values": values, "gap": [gs, ge], "decimals": d}
        tags.update(
            gap_length=ge - gs,
            roi_start=sc["s"],
            roi_length=sc["D"],
            roi_share=round(float(roi.mean()), 3),
            series_length=sc["L"],
        )
    else:
        T, H = slot["history_length"], slot["horizon"]
        values = [round(float(v), d) for v in y[:T]]
        roi = np.arange(T, T + H) >= sc["s"]
        target = slice(T, T + H)
        inp = {"values": values, "forecast_start": T, "horizon": H, "decimals": d}
        tags.update(
            history_length=T,
            horizon=H,
            roi_start=sc["s"],
            roi_length=int(roi.sum()),
            lead_steps=sc["s"] - T,
            roi_share=round(float(roi.mean()), 3),
        )
    if family == "delay":
        index = sc.get("x_index", np.arange(sc["L"]))
        inp["reference"] = {
            "name": "X",
            "start": int(index[0]),
            "values": [round(float(v), d) for v in sc["x_observed"]],
        }
        tags.update(usual_delay=ev["d0"], new_delay=ev["d"])
    if family == "self_repetition":
        tags.update(
            source_kind=ev["source_kind"], wrong_copy_ratio=round(sc["quality"]["wrong_copy_ratio"], 2)
        )
    rho = 1.0 / float(np.ptp([v for v in values if v is not None]))
    private = {
        "truth": y[target].tolist(),
        "gt_mean": sc["mean"][target].tolist(),
        "usual_mean": sc["usual"][target].tolist(),
        "roi_mask": roi.tolist(),
        "sigma": sigma,
        "normalization": rho,
        "event": ev,
        "censor": sc["censor"],
        "quality": sc["quality"],
        "usual_range": sc["S"],
        "base": {k: v for k, v in sc["base"].items() if k != "wave"},
        "seed_attempt": sc["attempt"],
    }
    rows = []
    for level in (1, 2):
        row = {
            "id": f"{sid}_L{level}",
            "version": VERSION[task],
            "task": task,
            "scene_id": sid,
            "pair_id": sid,
            "level": level,
            "condition": None,
            "axis": axis_of(family),
            "requirement": family,
            "input": dict(inp, context=sc["contexts"][level]),
            "tags": dict(tags, level=level, information_mode="explicit" if level == 1 else "relative"),
            "private": private,
        }
        rows.append(row)
    return rows


def build(task):
    rows = []
    for family, count in QUOTAS[task].items():
        for j in range(count):
            rows.extend(rows_for(task, family, j))
        print(f"{task.upper()} {family}: {count} scenes generated", flush=True)
    prompt = imp_prompt if task == "imp" else fc_prompt
    return {
        "records": rows,
        "prompts": [request(r["id"], task, VERSION[task], prompt(r)) for r in rows],
        "tags": [{"id": r["id"], "scene_id": r["scene_id"], **r["tags"]} for r in rows],
        "scenes": [
            {
                "scene_id": r["scene_id"],
                "task": task,
                "axis": r["axis"],
                "requirement": r["requirement"],
                "L1": r["id"],
                "L2": r["id"][:-1] + "2",
            }
            for r in rows
            if r["level"] == 1
        ],
    }
