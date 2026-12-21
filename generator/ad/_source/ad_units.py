"""Restore the original AD signal before the legacy whole-series z-score.

Re-render saved events and noise: inverting the rounded old inputs would lose
precision. The historical standardization is retained only for provenance.
"""
import numpy as np

from common import digest


def restore_original_units(row):
    # generation.py has already loaded these local legacy modules.
    from bases import render_ad, observed_stats
    from events import rate_multiplier, apply_additive, realize
    from build_ad import discord_ratios

    p = row["private"]
    assert "legacy_standardization" not in p, "AD units already restored"
    base, events = p["base"], p["events_raw"]
    usual, centre, latent = render_ad(base, jitter_seed=p["jitter_seed"])
    swing, offset = observed_stats(base, latent)
    centre = centre + offset
    mean, _, _ = render_ad(base, rate_multiplier(base["L"], base["P"], events),
                           jitter_seed=p["jitter_seed"])
    clips = apply_additive(mean, usual, centre, swing, events)
    origin = None
    for event in events:
        if event["family"] == "amplitude":
            origin = centre if event["anchor"] == "centre" else centre - swing / 2
            sl = slice(event["s"], event["s"] + event["D"])
            mean[sl] = origin[sl] + event["factor"] * (usual[sl] - origin[sl])
    noise = np.asarray(p["noise_raw"])
    raw = realize(mean, clips, noise)
    mu, sd = p.pop("scale_mean"), p.pop("scale_std")
    historical = np.round((raw - mu) / sd, 2).tolist()
    assert digest(historical) == digest(row["series"]), row["id"]
    p["legacy_standardization"] = {
        "mean": mu, "std": sd, "decimals": 2,
        "observations_sha256": digest(historical),
        "used_for_current_inputs": False,
    }
    p["input_units"] = "original_generated_before_whole_series_standardization"
    row["series"] = np.round(raw, 2).tolist()
    p.update(swing_displayed=float(swing), noise_sigma_displayed=base["noise_sigma"],
             usual_signal_displayed=np.round(usual, 4).tolist(),
             centre_line_displayed=np.round(centre, 4).tolist(),
             event_free_series=np.round(usual + noise, 4).tolist())
    if "full_mean_displayed" in p:
        p["full_mean_displayed"] = np.round(mean, 4).tolist()
    if "scaling_origin_displayed" in p:
        p["scaling_origin_displayed"] = None if origin is None else np.round(origin, 4).tolist()

    # Recompute diagnostics on the actual, newly rounded inputs as well.
    shown = np.asarray(row["series"])
    ratios = discord_ratios(shown, base["P"], [c["span"] for c in row["candidates"]])
    for candidate, event, ratio in zip(row["candidates"], events, ratios):
        for key in ("amount", "level", "bound"):
            if key in event:
                candidate[key] = round(event[key], 2)
        if event["family"] == "amplitude":
            candidate["range"] = round(event["factor"] * swing, 2)
        candidate["discord_ratio"] = round(float(ratio), 3)
        s, e = candidate["span"]
        seg = shown[s:e + 1]
        candidate["outside_usual_range_share"] = round(float(np.mean((seg > usual.max()) | (seg < usual.min()))), 3)
    if row["requirement"] not in ("amplitude", "duration"):
        index = row["target_idx"]
        row["tags"]["target_more_salient"] = bool(
            row["candidates"][index]["discord_ratio"] > row["candidates"][1 - index]["discord_ratio"])
