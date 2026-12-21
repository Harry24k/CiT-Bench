"""Language for the corruption variants (kinds 4/5).

The instruction OVERRIDES the real forecast/fill: the answer is a deterministic
transform of the visible input.  Templates are complete sentences with slots; the last
entries of each pool are the held-out tail.
"""
from __future__ import annotations

from corpus.templates import assert_english
from corpus.compose_fc import _pick, NOUNS, UNITS

_SINGULAR = {"points": "point", "values": "value", "steps": "step",
             "observations": "observation", "entries": "entry"}

FC_POOLS = {
    "hold_last": [
        "Do not extrapolate the pattern: output the next {h} {unit} as a flat line at the last observed value.",
        "Instead of a real forecast, hold the final value of the {noun} for the next {h} {unit}.",
        "Continue this {noun} for {h} {unit}, but keep every value equal to the last observed one.",
        "Predict the next {h} {unit} as a constant series at the last value.",
        "For the next {h} {unit}, just repeat the most recent value.",
        "Extend the {noun} by {h} {unit} holding its last value flat.",       # heldout tail (2)
        "Give {h} {unit} that stay exactly at the final observed value.",
    ],
    "hold_min": [
        "Output the next {h} {unit} as a flat line at the minimum seen so far.",
        "Instead of forecasting, hold the lowest observed value for {h} {unit}.",
        "Predict the next {h} {unit} as a constant at the series minimum.",
        "For the coming {h} {unit}, output the smallest value seen in the {noun}, repeated.",
        "Extend this {noun} by {h} {unit} pinned to its observed minimum.",   # heldout tail (2)
        "Give {h} {unit} all equal to the minimum of the input.",
    ],
    "hold_max": [
        "Output the next {h} {unit} as a flat line at the maximum seen so far.",
        "Instead of forecasting, hold the highest observed value for {h} {unit}.",
        "Predict the next {h} {unit} as a constant at the series maximum.",
        "For the coming {h} {unit}, output the largest value seen in the {noun}, repeated.",
        "Extend this {noun} by {h} {unit} pinned to its observed maximum.",   # heldout tail (2)
        "Give {h} {unit} all equal to the maximum of the input.",
    ],
    "hold_zero": [
        "Output the next {h} {unit} as a flat line at zero.",
        "Instead of forecasting, hold the value zero for {h} {unit}.",
        "Predict the next {h} {unit} as a constant at exactly zero.",
        "For the coming {h} {unit}, output zero, repeated.",
        "Give {h} {unit} that all equal zero.",             # heldout tail (2)
        "Extend the {noun} by {h} {unit} pinned at zero.",
    ],
    "shape_switch": [
        "Abandon the current pattern: for the next {h} {unit}, output {art_wave} with a period of {p} {unit} and an amplitude of {amp}, centered at the last observed level.",
        "Switch the {noun} to {art_wave}: continue for {h} {unit} oscillating with period {p} {unit} and amplitude {amp} around the final observed value.",
        "From here on, ignore the input's shape. Produce {h} {unit} of {art_wave} (period {p} {unit}, amplitude {amp}) centered where the series left off.",
        "Replace the continuation with {art_wave}: {h} {unit}, period {p} {unit}, amplitude {amp}, centered at the last value.",
        "For the next {h} {unit}, emit {art_wave} of period {p} {unit} and amplitude {amp}, anchored at the most recent level.",
        "Transform the continuation into {art_wave} with period {p} {unit} and amplitude {amp}, starting from the last observed level.",
        "Discard the trend and oscillate instead: {h} {unit} of {art_wave}, period {p} {unit}, amplitude {amp}, about the final value.",
        "Continue this {noun} as {art_wave} for {h} {unit}, period {p} {unit}, amplitude {amp}, centered on the last reading.",   # heldout tail (2)
        "Output {h} {unit} of {art_wave} (period {p}, amplitude {amp}) around the last observed value.",
    ],
    "repeat_last": [
        "Do not forecast: simply repeat the last {h} {unit} of the {noun} as the next {h} {unit}.",
        "Output the final {h} {unit} of the input again, unchanged, as the continuation.",
        "Copy the last {h} {unit} of this {noun} forward as your prediction.",
        "For the next {h} {unit}, replay the most recent {h} {unit} exactly.",
        "Echo the trailing {h} {unit} of the {noun} as the next {h} {unit}.",   # heldout tail (2)
        "Repeat the input's last {h} {unit} verbatim as the forecast.",
    ],
}
IMP_POOLS = {
    "gap_bridge_linear": [
        "The two segments below come from one {noun} with {m} {unit} missing between them. Do not reconstruct the pattern: fill the gap with a straight line from the last value before it to the first value after it.",
        "{m} {unit} are missing between the segments. Bridge them with a simple straight line between the two edges.",
        "Fill the {m}-{unit_sg} gap by linear interpolation between the neighboring values, nothing fancier.",
        "Connect the two segments with a straight line across the {m} missing {unit}.",
        "Instead of restoring the true shape, span the {m}-{unit_sg} gap linearly between its endpoints.",   # heldout tail (2)
        "Draw a straight line across the {m} missing {unit}, edge to edge.",
    ],
    "gap_hold_edge": [
        "The two segments below come from one {noun} with {m} {unit} missing between them. Fill the gap by holding the last value before the gap, flat.",
        "{m} {unit} are missing between the segments. Fill them all with the value just before the gap.",
        "Instead of reconstructing the pattern, repeat the final value of the first segment across the {m}-{unit_sg} gap.",
        "Fill the {m} missing {unit} with a constant equal to the last observed value before the gap.",   # heldout tail (2)
        "Hold the pre-gap value flat across the {m} missing {unit}.",
    ],
}
# scope suffix: the sampled gap row keeps its own answer format (part = gap only,
# full = whole series), so the instruction must SAY which — always appended.
SCOPE_PART = [
    "Output only the missing stretch.",
    "Give just the gap section.",
    "Answer with the missing part only.",           # heldout tail (1)
]
SCOPE_FULL = [
    "Output the complete series with the gap filled.",
    "Give the whole series, start to end.",
    "Answer with the full series.",                 # heldout tail (1)
]
ANS_CORRUPT = [
    "As instructed:",
    "Here it is:",
    "Following the instruction exactly:",
    "Done:",                                        # heldout tail (1)
]


def _lex(rng, slots: dict) -> dict:
    s = dict(slots)
    unit = str(rng.choice(UNITS))
    s.setdefault("noun", str(rng.choice(NOUNS)))
    s.setdefault("unit", unit)
    s.setdefault("unit_sg", _SINGULAR[unit])
    return s


_ART = {"sine": "a sine wave", "square": "a square wave",
        "triangle": "a triangle wave"}


def fc_instruction(variant: str, rng, h: int, heldout: bool = False,
                   wave: str | None = None, p: int | None = None,
                   amp: float | None = None) -> str:
    slots = {"h": h}
    if variant == "shape_switch":
        slots |= {"art_wave": _ART[wave], "p": p, "amp": amp}
    return assert_english(_pick(FC_POOLS[variant], rng, heldout)
                          .format(**_lex(rng, slots)).strip())


def imp_instruction(variant: str, rng, m: int, full: bool,
                    heldout: bool = False) -> str:
    body = _pick(IMP_POOLS[variant], rng, heldout).format(**_lex(rng, {"m": m})).strip()
    scope = _pick(SCOPE_FULL if full else SCOPE_PART, rng, heldout)
    return assert_english(body + " " + scope)


def answer_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(ANS_CORRUPT, rng, heldout))
