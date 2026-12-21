"""Language for the numeric constraint rows (kind 6).

A normal forecasting row plus one true and tight natural-language sentence about the
future window; the answer is the unchanged true future.  Sentences span
suppose / note / plain-fact / soft-cause frames; `passes.constraint` places the sentence
before or after the instruction.

Five variants: upper bound (ub), lower bound (lb), band, peak value (peak) and level shift
(shift).  Templates are complete sentences with slots; the last two entries of each pool are
the held-out tail.
"""
from __future__ import annotations

from corpus.templates import assert_english
from corpus.compose_fc import _pick, NOUNS, UNITS

_SINGULAR = {"points": "point", "values": "value", "steps": "step",
             "observations": "observation", "entries": "entry"}


def _lex(rng, slots: dict) -> dict:
    s = dict(slots)
    s.setdefault("noun", str(rng.choice(NOUNS)))
    unit = str(rng.choice(UNITS))
    s.setdefault("unit", unit)
    s.setdefault("unit_sg", _SINGULAR[unit])
    return s


POOLS = {
    "ub": [
        "Suppose that over the next {h} {unit}, the {noun} stays at or below {c}.",
        "Note that none of the coming {h} {unit} will exceed {c}.",
        "It is known that the {noun} does not rise above {c} in the forecast window.",
        "Planned capacity caps the {noun} at {c} for the next {h} {unit}.",
        "The next {h} {unit} cannot go above {c}.",
        "Assume the coming {h} {unit} remain no higher than {c}.",
        "For the next {h} {unit}, {c} acts as a hard ceiling on the {noun}.",
        "Whatever happens, the {noun} will top out at no more than {c} over the next {h} {unit}.",
        "Keep in mind that values above {c} are not possible in the coming {h} {unit}.",
        "An upper bound of {c} applies to the forecast window.",           # heldout tail (2)
        "Suppose the next {h} {unit} are bounded above by {c}.",
    ],
    "lb": [
        "Suppose that over the next {h} {unit}, the {noun} stays at or above {c}.",
        "Note that none of the coming {h} {unit} will fall below {c}.",
        "It is known that the {noun} does not drop under {c} in the forecast window.",
        "A guaranteed baseline keeps the {noun} at {c} or more for the next {h} {unit}.",
        "The next {h} {unit} cannot go below {c}.",
        "Assume the coming {h} {unit} remain no lower than {c}.",
        "For the next {h} {unit}, {c} acts as a hard floor under the {noun}.",
        "Whatever happens, the {noun} will bottom out at no less than {c} over the next {h} {unit}.",
        "Keep in mind that values below {c} are not possible in the coming {h} {unit}.",
        "A lower bound of {c} applies to the forecast window.",            # heldout tail (2)
        "Suppose the next {h} {unit} are bounded below by {c}.",
    ],
    "band": [
        "Suppose that the next {h} {unit} stay between {lo} and {hi}.",
        "Note that every one of the coming {h} {unit} lies in [{lo}, {hi}].",
        "It is known that the {noun} remains within {lo} to {hi} over the forecast window.",
        "Operating limits keep the {noun} between {lo} and {hi} for the next {h} {unit}.",
        "The next {h} {unit} cannot leave the range {lo} to {hi}.",
        "Assume the coming {h} {unit} are confined to [{lo}, {hi}].",
        "For the next {h} {unit}, the {noun} is bounded below by {lo} and above by {hi}.",
        "All of the next {h} {unit} will fall inside the range from {lo} to {hi}.",
        "Keep in mind that the forecast window is limited to values between {lo} and {hi}.",
        "Suppose the next {h} {unit} are bounded above by {hi} and below by {lo}.",  # heldout tail (2)
        "{lo} and {hi} bracket everything in the coming {h} {unit}.",
    ],
    "peak": [
        "Suppose that the highest value in the next {h} {unit} is {v}.",
        "Note that the coming {h} {unit} peak at {v}.",
        "It is known that the maximum over the forecast window equals {v}.",
        "The {noun} tops out at {v} within the next {h} {unit}.",
        "Assume the largest of the coming {h} {unit} is {v}.",
        "Expect a peak of {v} somewhere in the next {h} {unit}.",
        "The forecast window reaches {v} at its highest point.",
        "Nothing in the next {h} {unit} goes past its peak of {v}.",
        "The maximum of the coming {h} {unit} is {v}.",                    # heldout tail (2)
        "Suppose the next {h} {unit} peak at exactly {v}.",
    ],
    "shift": [
        "Suppose that the average of the next {h} {unit} is {d} {dir} the average so far.",
        "Note that over the coming {h} {unit} the mean level moves {d} {dir} the historical mean.",
        "It is known that the next {h} {unit} run, on average, {d} {dir} the input's average level.",
        "Expect the mean of the forecast window to sit {d} {dir} the observed mean.",
        "The average of the coming {h} {unit} lands {d} {dir} the history's average.",
        "Assume the forecast window's mean lies {d} {dir} the past mean.",
        "On average the next {h} {unit} come out {d} {dir} the level seen so far.",  # heldout tail (2)
        "Suppose the coming window's mean shifts {d} {dir} the historical average.",
    ],
}


def constraint_line(variant: str, rng, slots: dict, heldout: bool = False) -> str:
    return assert_english(_pick(POOLS[variant], rng, heldout)
                          .format(**_lex(rng, slots)).strip())
