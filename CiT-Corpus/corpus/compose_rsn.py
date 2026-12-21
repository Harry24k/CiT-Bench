"""Compositional instruction renderer for the waveform rows.

Beware the near-namesake `compose_fc`: same lexicon, different pools (see that module's
header).  This one keeps the "return the complete series" imputation wordings.

An instruction is assembled from [optional opener] + [task sentence pattern] x lexical
slots ({noun}, {unit}, verbs), which gives many surface forms per task while staying
deterministic (all choices from the caller's rng) and English-gated.

Layouts: text_first wordings stand before the series, ts_first wordings refer back to it
("the {noun} above").

HELD-OUT SLICE: the last HELDOUT_TAIL items of every pattern/opener pool are excluded
from normal sampling and drawn only with `heldout=True`.  Do not reorder pools.
"""
from __future__ import annotations


from corpus.templates import assert_english

HELDOUT_TAIL = 2            # per pool, reserved held-out wordings (large pools)


def _tail(pool: list[str]) -> int:
    """Held-out reservation per pool: 1 for pools of fewer than 8 sentences, so the small
    pools keep the majority of their wordings, else HELDOUT_TAIL."""
    return 1 if len(pool) < 8 else HELDOUT_TAIL

# ---------------------------------------------------------------- lexicon
NOUNS = ["series", "time series", "sequence", "signal", "data series",
         "history", "measurement series"]
UNITS = ["points", "values", "steps", "observations", "entries"]
FC_VERBS = ["predict", "forecast", "project", "extrapolate", "estimate"]
IMP_VERBS = ["fill in", "impute", "reconstruct", "recover", "estimate"]

# ---------------------------------------------------------------- openers (optional)
OPENER_P = 0.35
FC_OPEN_TEXT = [
    "Here is a {noun} of {n_in} {unit}.",
    "You are given a {noun} with {n_in} {unit}.",
    "The following {noun} has {n_in} {unit}.",
    "Below is a {noun} I have been tracking.",
    "Consider the {noun} that follows.",
    "I recorded this {noun} recently.",
    "Take the {noun} below as input.",
    "A {noun} of {n_in} {unit} is provided.",        # heldout tail starts here
    "This is a {noun} spanning {n_in} {unit}.",
]
FC_OPEN_TS = [
    "The {noun} above has {n_in} {unit}.",
    "You have just read a {noun} of {n_in} {unit}.",
    "That is a {noun} with {n_in} {unit}.",
    "The data above is a single {noun}.",
    "Above is the {noun} to work with.",              # heldout tail starts here
    "The {noun} shown above is the input.",
]
IMP_OPEN_TEXT = [
    "Here is a {noun} of {n_points} {unit}, some of which are missing.",
    "You are given a partially observed {noun} of {n_points} {unit}.",
    "The following {noun} has gaps in it.",
    "Below is a {noun} with some unobserved {unit}.",
    "This {noun} was recorded with occasional dropouts.",
    "An incomplete {noun} of {n_points} {unit} follows.",   # heldout tail starts here
    "Take the gappy {noun} below as input.",
]
IMP_OPEN_TS = [
    "The {noun} above is partially observed.",
    "That {noun} has gaps in it.",
    "The {noun} you just read is incomplete.",
    "Some {unit} of the {noun} above were never recorded.",  # heldout tail starts here
    "Above is a {noun} with missing {unit}.",
]

# ---------------------------------------------------------------- forecasting patterns
# Slots: {n} horizon, {n_in} input length, {noun}, {unit}, {verb}, {Verb}.
FC_TEXT = [
    "{Verb} the next {n} {unit} of this {noun}.",
    "{Verb} the following {n} {unit}.",
    "Please {verb} the next {n} {unit}.",
    "{Verb} how this {noun} continues for {n} more {unit}.",
    "What are the next {n} {unit} of this {noun}? {Verb} them.",
    "I need the next {n} {unit} of this {noun}.",
    "Give me a {n}-step forecast for this {noun}.",
    "Continue this {noun} for another {n} {unit}.",
    "Extend the {noun} by {n} {unit}.",
    "How does this {noun} evolve? {Verb} the next {n} {unit}.",
    "Your task is to {verb} the {n} {unit} that come after this {noun}.",
    "Produce the next {n} {unit} of the {noun} below.",
    "Based on this {noun}, {verb} its next {n} {unit}.",
    "Roll this {noun} forward by {n} {unit}.",
    "{Verb} {n} future {unit} for this {noun}.",
    "Provide the {n} {unit} that follow this {noun}.",
    "Look at this {noun} and {verb} its next {n} {unit}.",
    "The {noun} continues beyond what is shown; {verb} its next {n} {unit}.",
    "Complete the future of this {noun}: {n} more {unit}.",      # heldout tail starts here
    "Carry this {noun} forward {n} {unit}.",
]
FC_TS = [
    "{Verb} the next {n} {unit} of the {noun} above.",
    "Now {verb} its next {n} {unit}.",
    "Continue that {noun} for {n} more {unit}.",
    "What comes next? {Verb} the following {n} {unit}.",
    "Give me the {n} {unit} that follow.",
    "{Verb} how it continues over the next {n} {unit}.",
    "Extend the {noun} above by {n} {unit}.",
    "I need its next {n} {unit}.",
    "Based on the {noun} above, {verb} the next {n} {unit}.",
    "Roll it forward {n} {unit}.",
    "Please {verb} the {n} {unit} that come after it.",          # heldout tail starts here
    "Project the {noun} above {n} {unit} into the future.",
]

# ---------------------------------------------------------------- imputation patterns
# Slots: {n_points}, {noun}, {unit}, {fillverb}, {Fillverb}, and for the position
# variants {positions} (pre-rendered "3, 7, 12") / {n_missing}.
IMP_TEXT = [
    "{Fillverb} the missing {unit} and output the complete {noun} of {n_points} {unit}.",
    "Some {unit} are missing. {Fillverb} them and return all {n_points} {unit}.",
    "{Fillverb} every gap and write out the full {n_points}-point {noun}.",
    "Restore this {noun}: {fillverb} the missing {unit} and give the whole sequence of {n_points} {unit}.",
    "Please {fillverb} the gaps and respond with the entire {noun}, all {n_points} {unit} in order.",
    "Your task is to {fillverb} the unobserved {unit} and produce the complete {noun} of {n_points} {unit}.",
    "{Fillverb} the holes in this {noun} and output the full series of {n_points} {unit}.",
    "Estimate the missing {unit} and return the {noun} in full, {n_points} {unit} from first to last.",
    "Make this {noun} whole again: output all {n_points} {unit} with the gaps filled.",
    "{Fillverb} what is missing and give back the complete {n_points}-point sequence.",   # heldout
    "Complete the {noun} by filling its gaps; output {n_points} {unit}.",
]
IMP_TS = [
    "{Fillverb} the missing {unit} and output the complete {noun} of {n_points} {unit}.",
    "Now {fillverb} the gaps and return all {n_points} {unit}.",
    "{Fillverb} its missing {unit} and write out the full {n_points}-point sequence.",
    "Restore the {noun} above to its complete form of {n_points} {unit}.",
    "Estimate the unobserved {unit} and respond with the whole {noun}, {n_points} {unit} in order.",
    "Please {fillverb} every hole and give the entire series of {n_points} {unit}.",
    "Make it whole: output all {n_points} {unit} with the gaps filled in.",     # heldout
    "{Fillverb} what is missing above and return the complete sequence.",
]
IMP_TEXT_POS = [
    "{Unit_cap} {positions} of this {n_points}-point {noun} are missing. {Fillverb} them and output the complete series.",
    "Positions {positions} are unobserved. {Fillverb} them and return all {n_points} {unit}.",
    "This {noun} is missing {n_missing} {unit}, at positions {positions}. Produce the complete series of {n_points} {unit}.",
    "The values at positions {positions} are gone. {Fillverb} them and write out the whole {n_points}-point {noun}.",
    "{Fillverb} the entries at positions {positions}, then output the entire {noun} of {n_points} {unit}.",   # heldout
    "Missing: positions {positions}. Return the complete {n_points}-point series with them filled.",
]
IMP_TS_POS = [
    "In the {noun} above, positions {positions} are missing. {Fillverb} them and output the complete {n_points}-point series.",
    "Positions {positions} of the {noun} above are unobserved. {Fillverb} them and return the full sequence of {n_points} {unit}.",
    "It is missing {n_missing} {unit}, at positions {positions}. Give the complete series of {n_points} {unit}.",
    "The gaps sit at positions {positions}. {Fillverb} them and write out all {n_points} {unit}.",   # heldout
    "Fill positions {positions} and output the whole {n_points}-point series.",
]
IMP_TEXT_POS1 = [
    "The value at position {positions} of this {n_points}-point {noun} is missing. {Fillverb} it and output the complete series.",
    "Position {positions} is unobserved. {Fillverb} it and return all {n_points} {unit}.",
    "This {noun} is missing one value, at position {positions}. Produce the complete series of {n_points} {unit}.",   # heldout
    "One gap, at position {positions}: fill it and give the whole {n_points}-point series.",
]
IMP_TS_POS1 = [
    "In the {noun} above, position {positions} is missing. {Fillverb} it and output the complete {n_points}-point series.",
    "Position {positions} of the {noun} above is unobserved. {Fillverb} it and return the full sequence of {n_points} {unit}.",
    "It has a single gap, at position {positions}. Give the complete series of {n_points} {unit}.",   # heldout
]

# ---------------------------------------------------------------- response prefixes
FC_PREFIX = [
    "Here is the forecast:", "Here are the predicted values:", "Output:",
    "The predicted continuation is:", "Forecast:", "Here is the continuation:",
    "The next values are:", "Projected values:", "My forecast:",
    "Continuing the series:",                                     # heldout
    "The series continues as:",
]
IMP_PREFIX = [
    "Here is the completed series:", "The fully imputed series is:",
    "Filling in the missing values gives:", "Here is the series with all gaps filled:",
    "The complete series, with imputed values, is:", "Completed series:",
    "With the gaps filled in:", "The restored series is:",
    "Here is the whole series:",                                  # heldout
    "All values, missing ones filled:",
]


def _pick(pool: list[str], rng, heldout: bool = False):
    """Normal draws exclude the held-out tail; `heldout=True` draws ONLY from it."""
    k = len(pool) - _tail(pool)
    return str(pool[int(rng.integers(k, len(pool)))] if heldout
               else pool[int(rng.integers(0, k))])


def _lex(rng, extra: dict) -> dict:
    unit = str(rng.choice(UNITS))
    verb = str(rng.choice(FC_VERBS))
    fv = str(rng.choice(IMP_VERBS))
    return {"noun": str(rng.choice(NOUNS)), "unit": unit,
            "Unit_cap": unit.capitalize(),
            "verb": verb, "Verb": verb.capitalize(),
            "fillverb": fv, "Fillverb": fv[0].upper() + fv[1:],
            **extra}


def compose_fc(rng, n: int, n_in: int, layout: str, heldout: bool = False) -> str:
    slots = _lex(rng, {"n": n, "n_in": n_in})
    parts = []
    if rng.random() < OPENER_P:
        parts.append(_pick(FC_OPEN_TS if layout == "ts_first" else FC_OPEN_TEXT,
                           rng, heldout).format(**slots))
    parts.append(_pick(FC_TS if layout == "ts_first" else FC_TEXT,
                       rng, heldout).format(**slots))
    return assert_english(" ".join(parts))


def compose_imp(rng, n_points: int, holes_1based: list[int], layout: str,
                use_pos: bool, heldout: bool = False) -> str:
    n_missing = len(holes_1based)
    slots = _lex(rng, {"n_points": n_points, "n_missing": n_missing,
                       "positions": ", ".join(str(p) for p in holes_1based)})
    if not use_pos:
        pool = IMP_TS if layout == "ts_first" else IMP_TEXT
    elif n_missing == 1:
        pool = IMP_TS_POS1 if layout == "ts_first" else IMP_TEXT_POS1
    else:
        pool = IMP_TS_POS if layout == "ts_first" else IMP_TEXT_POS
    parts = []
    if not use_pos and rng.random() < OPENER_P:
        parts.append(_pick(IMP_OPEN_TS if layout == "ts_first" else IMP_OPEN_TEXT,
                           rng, heldout).format(**slots))
    parts.append(_pick(pool, rng, heldout).format(**slots))
    return assert_english(" ".join(parts))


def prefix_fc(rng, heldout: bool = False) -> str:
    return assert_english(_pick(FC_PREFIX, rng, heldout))


def prefix_imp(rng, heldout: bool = False) -> str:
    return assert_english(_pick(IMP_PREFIX, rng, heldout))
