"""Language pools for the text <-> series bridge tasks (kinds 32-35).

  t2ts (32)            text numbers -> series block
  ts2t (33)            series block -> text numbers
  ref_future (34)      forecast target from an affine-related reference that
                       COVERS the future window
  lead_indicator (35)  reference LEADS the target by k steps; its visible tail
                       determines the target's future
For 34/35 the target and the reference are each shown either as numbers or as a series
block: (target_rep, ref_rep) in {num,ts}^2.

Same machinery as `compose_align`: `_pick` with the held-out tail, facts injected as slots,
English gate.
"""
from __future__ import annotations

from corpus.templates import assert_english
from corpus.compose_rsn import _pick, NOUNS, UNITS  # noqa: F401  (NOUNS/UNITS via _lex)
import numpy as np

from corpus import codec


_SINGULAR = {"points": "point", "values": "value", "steps": "step",
             "observations": "observation", "entries": "entry"}


def _lex(rng, slots: dict) -> dict:
    s = dict(slots)
    s.setdefault("noun", str(rng.choice(NOUNS)))
    unit = str(rng.choice(UNITS))
    s.setdefault("unit", unit)
    s.setdefault("unit_sg", _SINGULAR[unit])
    return s


def num_text(x, nd: int = 2, k: int | None = None) -> str:
    """(L,) raw values -> the comma-separated text form of a series.

    `k` = the row's scale exponent selects the shared number grammar (`codec.fmt_val`,
    `decimals(k) = 4 - k`, trailing zeros stripped).  `k=None` writes `nd` fixed decimals,
    zero-padded."""
    if k is None:
        return ", ".join(f"{float(v):.{nd}f}" for v in np.asarray(x, float))
    return ", ".join(codec.fmt_val(float(v), k) for v in np.asarray(x, float))


_DEC_WORD = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def with_decimals(text: str, d: int) -> str:
    """Retune the ONE instruction template that names a precision ("... with two decimals").

    The pool itself is not edited (its order fixes the rng draws), so the phrase is patched
    on the way out; a text without the phrase is returned unchanged.  d = 0 has no decimals
    to promise, so the clause is dropped."""
    if "with two decimals" not in text:
        return text
    if d == 0:
        return text.replace(" with two decimals", "")
    return text.replace("with two decimals", f"with {_DEC_WORD.get(d, str(d))} decimals")


# ---------------------------------------------------------------- t2ts (32)
T2TS = [
    "The following {noun} is written out as plain numbers. Re-emit it as a "
    "series block.",
    "Convert this list of {unit} into a series block, preserving every value "
    "and the order.",
    "Here is a {noun} in text form. Output the same {noun} as a series block.",
    "Turn the numbers below into a series block of this {noun}. Do not change "
    "any value.",
    "Encode the listed {unit} of this {noun} as a series block.",
    "These numbers form a {noun}. Emit them as a series block, in order.",
    "Rewrite the following {noun}, given as text, as a series block.",
    "Take the {unit} listed below and produce the corresponding series block.",
    "The {noun} below is spelled out digit by digit. Express it as a series "
    "block instead.",
    "Pack the numeric {unit} of this {noun} into a series block.",
    "Transcribe this {noun} from its numeric list into a series block.",  # heldout tail (2)
    "Output the {unit} below as a series block, unchanged.",
]
T2TS_PREFIX = [
    "Here is the series block:", "As a series block:", "Encoded as a series:",
    "The same values as a series block:", "Series form:",
    "Here are those values as a series:",                      # heldout tail (2)
    "As requested, the series block:",
]

# ---------------------------------------------------------------- ts2t (33)
TS2T = [
    "Write out the {noun} above as plain numbers, separated by commas.",
    "Read the {noun} and list every value as text, in order, comma-separated.",
    "Transcribe this {noun} from its series block into a comma-separated list "
    "of numbers.",
    "Convert the {noun} above to text: list all its {unit} with two decimals.",
    "Spell out every value of this {noun} as numbers, comma-separated.",
    "Output the {unit} of the series block as a plain numeric list.",
    "List the contents of this {noun} as comma-separated numbers.",
    "Decode the series block of this {noun} into text numbers, keeping the "
    "order.",
    "Give the {unit} of the {noun} as text, one by one, separated by commas.",
    "Turn the series block into a written list of its {unit}.",
    "Report every value in this {noun} as a comma-separated list.",  # heldout tail (2)
    "Write the {noun} above out in numbers.",
]
TS2T_PREFIX = [
    "Values:", "Here are the values:", "As numbers:", "The values are:",
    "In text form:", "Comma-separated:",
    "Listing every value:",                                    # heldout tail (2)
    "The series reads:",
]

# ---------------------------------------------------------------- ref_future (34)
# {h}: horizon; the reference block/list covers history AND the next {h} steps.
REFFUT_EXTRA = [
    "The overlap between target and reference reveals a linear mapping; the "
    "reference alone continues into the next {h} {unit}. Apply the mapping "
    "and forecast the target.",
    "Everything the target will do in the next {h} {unit} is encoded in the "
    "reference, which covers that window. Recover the linear relation and "
    "output the target's next {h} {unit}.",
    "Match the target to the reference over their common stretch, then use "
    "the reference's extra {h} {unit} to predict the target.",
]
REFFUT = REFFUT_EXTRA + [
    "The reference {noun} below covers the same period as the target plus the "
    "next {h} {unit}. The target follows the reference up to scale and offset. "
    "Forecast the next {h} {unit} of the target.",
    "You are given a target {noun} and a reference that extends {h} {unit} "
    "beyond it. The two move together (linearly related). Predict the target's "
    "next {h} {unit}.",
    "A related reference series is provided, including the upcoming {h} {unit}. "
    "Using the relationship visible in the overlap, forecast the target for "
    "those {h} {unit}.",
    "The reference already shows the next {h} {unit}. Infer how the target "
    "maps onto the reference and output the target's next {h} {unit}.",
    "Target and reference are linearly related. The reference covers {h} "
    "{unit} more than the target. Extend the target by {h} {unit}.",
    "Use the reference {noun}, which includes the future window, to forecast "
    "the next {h} {unit} of the target.",
    "The reference runs {h} {unit} ahead in coverage. Determine the mapping "
    "from reference to target and predict the target's next {h} {unit}.",
    "Forecast the target's next {h} {unit}; the reference below already "
    "contains that window.",                                   # heldout tail (2)
    "With the reference covering the next {h} {unit}, produce the target "
    "forecast for those {h} {unit}.",
]
# ---------------------------------------------------------------- lead_indicator (35)
# {h}: horizon.  Half the rows also state the lead {k} explicitly.
LEAD_K = [
    "The reference {noun} leads the target by {k} {unit}: what the reference "
    "does now, the target does {k} {unit} later. Forecast the target's next "
    "{h} {unit}.",
    "The reference is a leading indicator with a lead of {k} {unit}. Use its "
    "recent values to predict the target's next {h} {unit}.",
    "Reference moves happen {k} {unit} before the target repeats them. "
    "Forecast the next {h} {unit} of the target.",
    "The target trails the reference by exactly {k} {unit}. Give the target's "
    "next {h} {unit}.",
    "Changes in the reference show up in the target {k} {unit} later. Predict "
    "the coming {h} {unit} of the target.",
    "With the reference running {k} {unit} ahead of the target, forecast the "
    "target for the next {h} {unit}.",
    "The reference anticipates the target by {k} {unit}, so its recent stretch "
    "already reveals the target's future. Output the next {h} {unit} of the "
    "target.",
    "Treat the reference as a {k}-{unit_sg} early copy of the target and "
    "produce the target's next {h} {unit}.",
    "The target lags the reference by {k} {unit}. Predict the target's next "
    "{h} {unit}.",                                             # heldout tail (2)
    "Knowing the reference leads by {k} {unit}, extend the target by {h} {unit}.",
]
LEAD_NOK = [
    "The reference {noun} is a leading indicator of the target: the target "
    "repeats the reference's moves after a fixed delay. Work out the delay "
    "from the overlap and forecast the target's next {h} {unit}.",
    "The reference leads the target by some fixed number of {unit}. Determine "
    "the lead from the data and predict the target's next {h} {unit}.",
    "The target follows the reference with a constant unknown delay. Use the "
    "visible overlap to find it, then forecast the next {h} {unit} of the "
    "target.",
    "Some fixed lag separates the reference from the target. Estimate it from "
    "where their shapes line up, then give the target's next {h} {unit}.",
    "The reference moves first; the target copies it after an unstated delay. "
    "Infer the delay and forecast the target's coming {h} {unit}.",
    "There is a constant lead between the reference and the target, not given "
    "here. Recover it from the data and predict the next {h} {unit} of the "
    "target.",
    "The reference foreshadows the target with a fixed but unspecified lag. "
    "Forecast the target's next {h} {unit}.",
    "How far ahead the reference runs is for you to determine. Once you have "
    "the lag, output the target's next {h} {unit}.",
    "A leading reference is given; its influence reaches the target after a "
    "fixed delay. Forecast the target's next {h} {unit}.",     # heldout tail (2)
    "Find the constant lag between reference and target, then extend the "
    "target by {h} {unit}.",
]
FC_PREFIX = [
    "Here is the forecast:", "The target's next values are:", "Forecast:",
    "Continuing the target:", "The predicted continuation is:",
    "Here is the target's continuation:",                      # heldout tail (2)
    "Predicted values follow:",
]

POOLS = {"t2ts": T2TS, "ts2t": TS2T, "ref_future": REFFUT,
         "lead_k": LEAD_K, "lead_nok": LEAD_NOK}
PREFIX = {"t2ts": T2TS_PREFIX, "ts2t": TS2T_PREFIX,
          "ref_future": FC_PREFIX, "lead_indicator": FC_PREFIX}


def instruction(pool: str, slots: dict, rng, heldout: bool = False) -> str:
    return assert_english(_pick(POOLS[pool], rng, heldout).format(**_lex(rng, slots)))


def prefix(task: str, rng, heldout: bool = False) -> str:
    return assert_english(_pick(PREFIX[task], rng, heldout))
