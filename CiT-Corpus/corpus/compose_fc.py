"""Compositional instruction renderer for the Chronos-based forecasting/imputation rows.

Beware the near-namesake `compose_rsn`: the two modules share the lexicon (`NOUNS`,
`UNITS`, `_pick`, `_lex`) but NOT the pools -- this one owns the "answer the missing values
only" imputation wordings and the date-bounded `FC_UNTIL_*` family, and `compose_rsn` owns
the "return the complete series" wordings.

An instruction is assembled from [optional opener] + [task sentence pattern] x lexical
slots ({noun}, {unit}, verbs), which gives many surface forms per task while staying
deterministic (all choices from the caller's rng) and English-gated.

Layouts: text_first wordings stand before the series, ts_first wordings refer back to it
("the {noun} above").  The caller places the series itself (and an optional index channel
directly above it).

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

# Horizon-by-date forecasting (paired with a date Index channel): the horizon is given as an
# END TIME {end} instead of a point count, so the number of points has to be worked out
# from the Index channel's start and step.
# Slots: {end}, {noun}, {unit}, {verb}, {Verb}.
FC_UNTIL_TEXT = [
    "{Verb} this {noun} up to and including {end}.",
    "{Verb} how this {noun} continues through {end}.",
    "Extend the {noun} until {end}, inclusive.",
    "Continue this {noun} to {end}.",
    "I need this {noun} forecast through {end}.",
    "Please {verb} every value from the end of the data through {end}.",
    "Roll this {noun} forward until {end}.",
    "Based on this {noun}, {verb} its values up to {end}.",
    "Produce the continuation of the {noun} below through {end}.",
    "Your task is to {verb} this {noun} onward through {end}.",
    "Carry this {noun} forward to {end}.",             # heldout tail (2)
    "Give me the forecast of this {noun} up to {end}.",
]
FC_UNTIL_TS = [
    "{Verb} the {noun} above up to and including {end}.",
    "Now {verb} its continuation through {end}.",
    "Continue that {noun} until {end}.",
    "Extend it through {end}.",
    "What happens next? {Verb} up to {end}.",
    "Based on the {noun} above, {verb} its values through {end}.",
    "Roll it forward to {end}.",
    "Project the {noun} above through {end}.",         # heldout tail (2)
    "I need its forecast up to {end}.",
]


def compose_fc_until(rng, end: str, layout: str, n_in: int,
                     heldout: bool = False) -> str:
    slots = _lex(rng, {"end": end, "n_in": n_in})
    parts = []
    if rng.random() < OPENER_P:
        parts.append(_pick(FC_OPEN_TS if layout == "ts_first" else FC_OPEN_TEXT,
                           rng, heldout).format(**slots))
    parts.append(_pick(FC_UNTIL_TS if layout == "ts_first" else FC_UNTIL_TEXT,
                       rng, heldout).format(**slots))
    return assert_english(" ".join(parts))


# ---------------------------------------------------------------- imputation patterns
# Slots: {n_points}, {noun}, {unit}, {fillverb}, {Fillverb}, and for the position
# variants {positions} (pre-rendered "3, 7, 12") / {n_missing}.
IMP_TEXT = [
    "{Fillverb} the missing {unit} of this {n_points}-point {noun} and report only those values, in order.",
    "Some {unit} are missing. {Fillverb} them and give just the missing values, oldest first.",
    "{Fillverb} every gap and output only the filled-in values, in position order.",
    "Estimate what belongs in the gaps of this {noun} and list those values alone.",
    "Your task is to {fillverb} the unobserved {unit}; answer with the missing values only.",
    "Work out the values that are missing and reply with them, nothing else.",
    "Give your best estimates for the gaps: output just those {n_missing} values in order.",
    "{Fillverb} the holes in this {noun} and report the recovered values only.",
    "Reply with only the values that were missing, in order of position.",       # heldout
    "Estimate the missing {unit} and list just them.",
]
IMP_TS = [
    "{Fillverb} the missing {unit} and report only those values, in order.",
    "Now {fillverb} the gaps and give just the missing values, oldest first.",
    "{Fillverb} its missing {unit}; output only the filled-in values.",
    "Estimate what belongs in its gaps and list those values alone.",
    "Answer with the missing values only, in position order.",
    "Work out the unobserved {unit} above and reply with them, nothing else.",
    "Give just the recovered values, in order.",                                 # heldout
    "{Fillverb} what is missing above and report only those values.",
]
IMP_TEXT_POS = [
    "{Unit_cap} {positions} of this {n_points}-point {noun} are missing. {Fillverb} them and output only those values, in that order.",
    "Positions {positions} are unobserved. Give the values for exactly those positions, in order.",
    "This {noun} is missing {n_missing} {unit}, at positions {positions}. Report the {n_missing} missing values only.",
    "The values at positions {positions} are gone. {Fillverb} them and reply with just those values.",
    "{Fillverb} the entries at positions {positions} and answer with those values alone.",   # heldout
    "Missing: positions {positions}. Output only the values that belong there, in order.",
]
IMP_TS_POS = [
    "In the {noun} above, positions {positions} are missing. {Fillverb} them and output only those values, in order.",
    "Positions {positions} of the {noun} above are unobserved. Give the values for exactly those positions.",
    "It is missing {n_missing} {unit}, at positions {positions}. Report the missing values only, in order.",
    "The gaps sit at positions {positions}. Reply with just those values.",       # heldout
    "Fill positions {positions} and answer with those values alone."
]
IMP_TEXT_POS1 = [
    "The value at position {positions} of this {n_points}-point {noun} is missing. {Fillverb} it and answer with that single value.",
    "Position {positions} is unobserved. Give the value for that position only.",
    "This {noun} is missing one value, at position {positions}. Report just that value.",   # heldout
    "One gap, at position {positions}: reply with the value that belongs there.",
]
IMP_TS_POS1 = [
    "In the {noun} above, position {positions} is missing. {Fillverb} it and answer with that single value.",
    "Position {positions} of the {noun} above is unobserved. Give the value for that position only.",
    "It has a single gap, at position {positions}. Report just that value.",      # heldout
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
    "Here are the missing values:", "The imputed values are:",
    "Filling in the gaps gives:", "The recovered values, in order:",
    "Missing values:", "My estimates for the gaps:",
    "The values that belong in the gaps:",
    "In position order, the missing values are:",                 # heldout
    "Estimated gap values:",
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
