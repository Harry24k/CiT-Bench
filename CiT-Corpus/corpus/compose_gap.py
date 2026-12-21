"""Language for the gap-imputation variants (kinds 2/3).

Two segments of one series are shown as separate blocks; a contiguous run of {m}
points is missing between them.  Kind 2 answers the GAP ONLY, kind 3 answers the
FULL reconstructed series.  The missing count is always stated.  Templates are complete
sentences with slots; the last entries of each pool are the held-out tail.
"""
from __future__ import annotations

from corpus.templates import assert_english
from corpus.compose_fc import _pick, NOUNS, UNITS

_PLURAL = {"series": "series", "time series": "time series",
           "sequence": "sequences", "signal": "signals",
           "data series": "data series", "history": "histories",
           "measurement series": "measurement series"}

LABEL_PAIRS = [
    ("Front segment:", "Back segment:"),
    ("Before the gap:", "After the gap:"),
    ("First part:", "Second part:"),
]

GAP_PART = [
    "The two segments below come from one {noun}; {m} consecutive {unit} between them are missing. Output only the missing {unit}.",
    "A single {noun} was cut into the two segments shown, losing the {m} {unit} in between. Produce those missing {unit}.",
    "Between the two segments of this {noun}, {m} {unit} were lost. Give just the section that fits in the gap.",
    "These segments are the start and end of one {noun} with a gap of {m} {unit} in the middle. Output what belongs in the gap.",
    "One {noun}, two visible segments, {m} missing {unit} between them: write out the missing stretch only.",
    "The gap between the two segments spans {m} {unit}. Fill in exactly that stretch.",
    "{m} consecutive {unit} are missing between the two segments of this {noun}. Output the missing section.",
    "Recover the {m} {unit} that connect the first segment to the second.",
    "The two pieces below sandwich a missing run of {m} {unit}. Produce that run.",       # heldout tail (2)
    "A stretch of {m} {unit} is absent between the two segments. Output the absent stretch only.",
]
GAP_FULL = [
    "The two segments below come from one {noun}; {m} consecutive {unit} between them are missing. Reconstruct the complete {noun} of {L} {unit}.",
    "A single {noun} of {L} {unit} was cut into the two segments shown, losing {m} {unit} in between. Output the full {noun}, gap filled.",
    "Between the two segments, {m} {unit} were lost. Write out the entire {noun}, all {L} {unit} from start to end.",
    "These are the start and end of one {noun} with {m} missing {unit} in the middle. Produce the whole {noun} of {L} {unit}.",
    "Rebuild the complete {L}-{unit_sg} {noun} from the two segments, filling the {m}-{unit_sg} gap.",
    "The gap spans {m} {unit}. Output the full {noun} with the gap filled, {L} {unit} in total.",
    "Reconstruct the whole {noun} ({L} {unit}), including the {m} missing {unit} between the segments.",
    "Join the two segments into the original {noun} of {L} {unit} by filling in the {m} missing {unit}.",
    "Restore the entire {noun}: {L} {unit}, with the missing middle of {m} {unit} filled in.",   # heldout tail (2)
    "Give the complete {noun} of {L} {unit}; the {m} {unit} between the segments must be filled.",
]
ANS_GAP = [
    "Here are the missing {unit}:",
    "The missing section:",
    "Filling the gap:",
    "The gap contains:",                            # heldout tail (1)
]
ANS_FULL = [
    "Here is the complete {noun}:",
    "The full {noun}, gap filled:",
    "Reconstructed in full:",
    "The whole {noun}:",                            # heldout tail (1)
]
_SINGULAR = {"points": "point", "values": "value", "steps": "step",
             "observations": "observation", "entries": "entry"}


def _lex(rng, slots: dict) -> dict:
    s = dict(slots)
    noun = str(rng.choice(NOUNS))
    unit = str(rng.choice(UNITS))
    s.setdefault("noun", noun)
    s.setdefault("noun_pl", _PLURAL[noun])
    s.setdefault("unit", unit)
    s.setdefault("unit_sg", _SINGULAR[unit])
    return s


def labels(rng) -> tuple[str, str]:
    a, b = LABEL_PAIRS[int(rng.integers(0, len(LABEL_PAIRS)))]
    return a, b


def instruction(mode: str, rng, m: int, L: int, heldout: bool = False) -> str:
    pool = GAP_PART if mode == "part" else GAP_FULL
    s = _lex(rng, {"m": m, "L": L})
    return assert_english(_pick(pool, rng, heldout).format(**s).strip())


def answer_prefix(mode: str, rng, heldout: bool = False) -> str:
    pool = ANS_GAP if mode == "part" else ANS_FULL
    return assert_english(_pick(pool, rng, heldout).format(**_lex(rng, {})).strip())
