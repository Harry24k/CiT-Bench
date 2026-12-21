"""Random partial-clipping episodes with explicitly observable answer support.

Keep the reviewed base, threshold pair and original noise. Sample application
windows independently of extrema; annotate the first through last clipped
sample, including unchanged samples between clipped runs. Private application
windows are never supplied to the model.
"""

from collections import Counter

import numpy as np

from .config import AD_INTERVAL_POLICY, BOUNDING_POLICY, digest


def redesign_bounding(row):
    from ..bases import observed_stats, render_ad
    from ..util import rng_for
    from .config import SEED
    from .salience import discord_ratios

    p = row["private"]
    base, old_events = p["base"], p["events_raw"]
    usual, centre, latent = render_ad(base, jitter_seed=p["jitter_seed"])
    swing, offset = observed_stats(base, latent)
    centre += offset
    clean = usual + np.asarray(p["noise_raw"])
    L, P = base["L"], base["P"]
    order = sorted(range(2), key=lambda i: old_events[i]["s"])
    rng = rng_for(SEED, row["scene_id"] + "|partial-bounding-v1")
    rejections = Counter()
    for attempt in range(BOUNDING_POLICY["max_attempts"]):
        lengths = rng.integers(P, int(2.5 * P) + 1, size=2)
        gap = int(rng.integers(P, 2 * P + 1))
        available = L - 2 * P - int(sum(lengths)) - gap
        if available < 2 * P:
            rejections["layout"] += 1
            continue
        cursor = int(rng.integers(2 * P, available + 1))
        result = clean.copy()
        events, candidates = [None, None], [None, None]
        valid = True
        for index in order:
            length = int(lengths[index])
            s, e = cursor, cursor + length
            cursor = e + gap
            old = old_events[index]
            event = {
                "family": "bounding",
                "side": old["side"],
                "bound": old["bound"],
                "s": s,
                "D": length,
                "extent": length,
            }
            signed_offset = old["bound"] if old["side"] == "upper" else -old["bound"]
            # Tie L2's reference to the observable first clipped sample, not
            # to the private application window. Solve for a self-consistent
            # first clip under a constant absolute threshold.
            for first_step in range(s, e):
                limit = float(centre[first_step] + signed_offset)
                proposed = np.flatnonzero((clean[s:e] - limit) * (1 if old["side"] == "upper" else -1) > 0)
                if len(proposed) and s + proposed[0] == first_step:
                    break
            else:
                rejections["no_first_clip_reference"] += 1
                valid = False
                break
            event.update(absolute_bound=limit, reference_step=first_step)
            excess = (clean[s:e] - limit) * (1 if old["side"] == "upper" else -1)
            mask = excess > 0
            on = np.flatnonzero(mask)
            if len(on) < BOUNDING_POLICY["min_clipped_samples"]:
                rejections["too_few_clipped"] += 1
                valid = False
                break
            first, last = int(on[0]), int(on[-1])
            interior = mask[first : last + 1]
            if np.count_nonzero(~interior) < BOUNDING_POLICY["min_unclipped_inside_answer"]:
                rejections["no_interior_pattern"] += 1
                valid = False
                break
            # Endpoints belong to visible short plateaus, not lone rounding-
            # or noise-induced contacts. This is a generation quality check,
            # not an endpoint value or position exposed to the model.
            if not mask[first : first + 2].all() or not mask[last - 1 : last + 1].all():
                rejections["isolated_endpoint"] += 1
                valid = False
                break
            margin = max(0.02, base["noise_sigma"])
            if min(excess[first], excess[last]) < margin:
                rejections["weak_endpoint"] += 1
                valid = False
                break
            result[s:e] = (
                np.minimum(clean[s:e], limit) if old["side"] == "upper" else np.maximum(clean[s:e], limit)
            )
            events[index] = event
            span = [s + first, s + last]
            candidates[index] = {
                **event,
                "bound": round(old["bound"], 2),
                "span": span,
                "span_visible": span,
                "application_span": [s, e - 1],
                "clipped_indices": (on + s).tolist(),
                "clipped_share_in_answer": float(np.mean(interior)),
                "clipped_runs": int(
                    np.count_nonzero(np.diff(np.r_[False, interior, False].astype(int)) == 1)
                ),
            }
        if valid:
            # The absolute L1 bands must also distinguish A/B despite drift
            # between the two episodes. Relative bands already separate them.
            half_width = AD_INTERVAL_POLICY["half_width_in_reference_units"] * swing / 2
            bands = [
                [round(ev["absolute_bound"] + side * half_width, 2) for side in (-1, 1)] for ev in events
            ]
            if not (bands[0][1] < bands[1][0] or bands[1][1] < bands[0][0]):
                rejections["absolute_bands_overlap"] += 1
                continue
            break
    else:
        raise RuntimeError((row["scene_id"], "partial bounding sampling exhausted", dict(rejections)))

    p["replaced_scene"] = {
        "observations_sha256": digest(row["series"]),
        "answer_sha256": digest(row["answer"]),
        "legacy_standardization": p.pop("legacy_standardization"),
    }
    p["events_raw"] = events
    p["bounding_sampling"] = {
        "policy": BOUNDING_POLICY["version"],
        "attempts": attempt + 1,
        "rejections": dict(rejections),
    }
    p["full_mean_displayed"] = np.round(usual, 4).tolist()  # before observation clipping
    p.pop("std_shift", None)  # no longer the historical signal's variance diagnostic
    row["series"] = np.round(result, 2).tolist()
    ratios = discord_ratios(row["series"], P, [c["span"] for c in candidates])
    for candidate, ratio in zip(candidates, ratios):
        candidate["discord_ratio"] = round(float(ratio), 3)
        s, e = candidate["span"]
        seg = result[s : e + 1]
        candidate["outside_usual_range_share"] = round(
            float(np.mean((seg > usual.max()) | (seg < usual.min()))), 3
        )
    row["candidates"] = candidates
    target = row["target_idx"]
    row["answer"] = dict(zip(("start", "end"), candidates[target]["span"]))
    row["boundary_version"] = BOUNDING_POLICY["version"]
    row["tags"]["target_more_salient"] = (
        candidates[target]["discord_ratio"] > candidates[1 - target]["discord_ratio"]
    )
    row["tags"]["bounding_boundary"] = BOUNDING_POLICY["answer_span"]
    row["provenance"].update(
        reused_scene=False, reused_base_and_noise=True, scene_revision=BOUNDING_POLICY["version"]
    )
