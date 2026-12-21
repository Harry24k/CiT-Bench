"""Compositional language for the multi-series tasks (concat / positional_copy / split /
lead_lag / locate_subseq / continuation_match / multi_qa).

Assembly rule: units are COMPLETE SENTENCES or closed slots only -- never mid-sentence
splicing.  Layers: [opener p=0.35] [instruction pattern x slots] [format directive p~0.5];
labels are MANDATORY on every block and the chosen label style is synchronised across
blocks, instruction references and the answer.

Facts never come from language: positions, lags, labels, counts are computed by the
builder and injected as slots.  The last entries of every pool are the held-out tail
(same `_pick` contract as `compose_rsn`).
"""
from __future__ import annotations

from corpus.templates import assert_english
from corpus.compose_rsn import _pick, NOUNS, UNITS

OPENER_P = 0.35
DIRECTIVE_P = 0.5


# ---------------------------------------------------------------- label styles
# block_label: what is printed before a TS block.  ref: how the instruction/answer
# refers to that block.  One style per example, drawn by the builder.
def _ordinal(i: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}[i]


LABEL_STYLES = {
    "series":  {"block": lambda i: f"Series {i}:",
                "ref":   lambda i: f"Series {i}",
                "answer": lambda i: f"Series {i}"},
    "letter":  {"block": lambda i: f"{chr(64 + i)}:",
                "ref":   lambda i: chr(64 + i),
                "answer": lambda i: chr(64 + i)},
    "bracket": {"block": lambda i: f"[{i}]",
                "ref":   lambda i: f"[{i}]",
                "answer": lambda i: str(i)},
}
STYLE_NAMES = sorted(LABEL_STYLES)


def draw_style(rng) -> str:
    return str(rng.choice(STYLE_NAMES))


def block_label(style: str, i: int) -> str:
    return LABEL_STYLES[style]["block"](i)


def ref(style: str, i: int) -> str:
    return LABEL_STYLES[style]["ref"](i)


def answer_token(style: str, i: int) -> str:
    return LABEL_STYLES[style]["answer"](i)


# ---------------------------------------------------------------- openers
# Split by block position: "below/follow" wording is only valid when the blocks come
# AFTER the text (text_first layout); "above" wording only when they came before.
OPEN_MULTI_BELOW = [
    "Here are {n} {noun_pl}.",
    "You are given {n} {noun_pl}.",
    "Consider the {n} {noun_pl} below.",
    "The following {n} {noun_pl} were recorded separately.",
    "Below are {n} labelled {noun_pl}.",
    "{n_cap} {noun_pl} follow.",                   # heldout tail (2)
    "Inspect the {n} {noun_pl} below.",
]
OPEN_MULTI_ABOVE = [
    "The {n} {noun_pl} above were recorded separately.",
    "You have just seen {n} {noun_pl}.",
    "Above are {n} labelled {noun_pl}.",
    "Those were {n} {noun_pl}.",                   # heldout tail (2)
    "Consider the {n} {noun_pl} above.",
]
OPEN_SINGLE_BELOW = [
    "Here is a {noun}.",
    "Consider the following {noun}.",
    "You are given a {noun}.",
    "Below is a {noun} to analyze.",
    "The {noun} below was recorded in one session.",     # heldout tail (2)
    "One {noun} follows.",
]
OPEN_SINGLE_ABOVE = [
    "The {noun} above is the input.",
    "You have just read a {noun}.",
    "Consider the {noun} above.",
    "That was a single {noun}.",                   # heldout tail (2)
    "Above is one {noun}.",
]


def _opener_pool(n_blocks: int, layout: str) -> list[str]:
    if n_blocks >= 2:
        return OPEN_MULTI_BELOW if layout == "text_first" else OPEN_MULTI_ABOVE
    return OPEN_SINGLE_BELOW if layout == "text_first" else OPEN_SINGLE_ABOVE

# ---------------------------------------------------------------- format directives
DIR_LABEL = [
    "Respond with the label only.",
    "Answer with just the label.",
    "Give only the label of your choice.",
    "Reply with the label and nothing else.",
    "Your answer should be a single label.",       # heldout tail (2)
    "State only the label.",
]
DIR_NUMBER = [
    "Answer with a single number.",
    "Respond with the number only.",
    "Give just the number.",
    "Reply with one number and nothing else.",
    "Your answer should be a single number.",      # heldout tail (2)
    "State only the number.",
]
DIR_DATE = [
    "Answer with the date only.",
    "Respond with just the date.",
    "Give only the date.",
    "Reply with the date and nothing else.",       # heldout tail (2)
    "State only the date.",
]
DIR_SENTENCE = [
    "Answer in a complete sentence.",
    "Reply with a short sentence.",
    "Give your answer as a full sentence.",
    "State your answer in one sentence.",          # heldout tail (2)
    "Respond with a brief sentence.",
]

# ---------------------------------------------------------------- instruction pools
CONCAT = [
    "Concatenate the two {noun_pl}, {A} followed by {B}, and output the result.",
    "Join {A} and {B} into a single {noun}, in that order.",
    "Append {B} to the end of {A} and output the combined {noun}.",
    "Merge the two {noun_pl} into one, starting with {A} and continuing with {B}.",
    "Output one {noun} that is {A} immediately followed by {B}.",
    "Stitch {A} and {B} together into a single {noun}, {A} first.",
    "Combine the two {noun_pl} end to end, beginning with {A}.",
    "Produce the {noun} obtained by placing {B} right after {A}.",
    "Chain {A} and {B} into one continuous {noun}.",
    "Attach {B} after {A} and give the full {noun}.",
    "Link the two {noun_pl} into one, {A} before {B}.",          # heldout tail (2)
    "Write out the single {noun} formed by {A} then {B}.",
]
POSITIONAL_COPY = [
    "Output the {ord} {noun} exactly as it was given.",
    "Repeat the {ord} {noun}.",
    "Write out the {ord} {noun} again.",
    "Reproduce the {ord} {noun} unchanged.",
    "Copy the {ord} {noun} as your answer.",
    "Return the {ord} {noun} exactly.",
    "Echo the {ord} {noun}.",
    "Output {T} again, unchanged.",
    "Reproduce {T} exactly as shown.",
    "Give me the {ord} {noun} once more.",
    "Print the {ord} {noun} one more time.",       # heldout tail (2)
    "Repeat {T} exactly.",
]
SPLIT_AT = [
    "Split the {noun} into its first {k} {unit} and the rest, and output both parts.",
    "Divide this {noun} after {unit_ref} {k}: give the first part and the remaining part.",
    "Cut the {noun} at position {k} and output the two pieces in order.",
    "Break the {noun} into the first {k} {unit} and the remainder, and show both.",
    "Separate the first {k} {unit} from the rest of the {noun} and output the two segments.",
    "Take the first {k} {unit} as one part and the rest as another; output both.",
    "Partition the {noun} at {unit_ref} {k} and write out each part.",
    "Slice the {noun} after the first {k} {unit} and give both slices.",
    "Split this {noun} at position {k} and output each side.",   # heldout tail (2)
    "Divide the {noun} into its first {k} {unit} and what follows; output both.",
]
SPLIT_AT_IDX = [
    "Split the {noun} into everything up to index {K} (inclusive) and the rest, and output both parts.",
    "Divide this {noun} right after index {K}: give the first part and the remaining part.",
    "Cut the {noun} just past index {K} and output the two pieces in order.",
    "Break the {noun} at index {K}, keeping that {unit_sg} in the first part, and show both parts.",
    "Separate the {unit} up to and including index {K} from the rest of the {noun} and output the two segments.",
    "Take the {unit} through index {K} as one part and the rest as another; output both.",
    "Partition the {noun} after index {K} and write out each part.",
    "Slice the {noun} after index {K} and give both slices.",
    "Split this {noun} after index {K} and output each side.",   # heldout tail (2)
    "Divide the {noun} into the part ending at index {K} and what follows; output both.",
]
SPLIT_AUTO = [
    "This {noun} consists of two segments with clearly different behavior. Split it where the behavior changes and output both segments.",
    "The {noun} switches from one pattern to another. Find the change point and output the two parts.",
    "Two different regimes make up this {noun}. Separate them and output each part.",
    "Detect where this {noun} changes character and split it there, outputting both pieces.",
    "The {noun} below is two different patterns joined together. Recover the two parts.",
    "Locate the boundary between the two distinct patterns in this {noun} and output each side.",
    "Split this {noun} into its two structurally different segments.",
    "Identify the transition point in the {noun} and output the segment before it and the segment after it.",
    "This {noun} was made by joining two different patterns. Undo the join and output both.",   # heldout tail (2)
    "Find where the pattern changes and cut the {noun} into its two parts.",
]
LEAD_LAG_K = [
    "The two {noun_pl} record the same underlying process at a time offset. By how many {unit} are they shifted relative to each other?",
    "{A} and {B} follow the same underlying process, shifted in time. What is the size of the shift, in {unit}?",
    "The two {noun_pl} are time-shifted copies of one source. How many {unit} apart are they?",
    "One of these {noun_pl} is a delayed copy of the other. What is the delay, in {unit}?",
    "By how many {unit} is {B} offset from {A}?",
    "The same process appears in both {noun_pl} with a lag. How large is the lag, in {unit}?",
    "Measure the time offset between {A} and {B}, in {unit}.",
    "These two {noun_pl} differ only by a time shift. Give the shift in {unit}.",
    "How many {unit} of delay separate the two {noun_pl}?",       # heldout tail (2)
    "What is the time offset, in {unit}, between {A} and {B}?",
]
# direction question pools are SPLIT BY TARGET so the builder always knows which
# block the pattern asks for ("earlier" = the recording that begins first,
# "later" = the delayed copy).  Mixing them in one pool would detach facts from language.
LEAD_LAG_DIR = {
    "earlier": [
        "{A} and {B} capture the same process at a time offset. Which recording started earlier?",
        "Between {A} and {B}, which recording began first?",
        "The two {noun_pl} record the same process; one recording began before the other. Which one?",
        "Which of the two {noun_pl} covers the earlier time window?",
        "Which of the two recordings started earlier, {A} or {B}?",   # heldout tail (1)
    ],
    "later": [
        "The two {noun_pl} record the same process, but one recording started later. Which one is the delayed recording?",
        "One of these {noun_pl} is a delayed copy of the other. Which is the delayed one?",
        "One recording started later than the other. Which one?",
        "The same process was captured twice, with one capture starting later. Which {noun} is the later capture?",
        "Which {noun} is the delayed copy?",                          # heldout tail (1)
    ],
}
LOCATE = [
    "{B} is a fragment cut out of {A}. At which position in {A} does it start? Positions are 1-based.",
    "{B} was extracted from {A}. Give the 1-based starting position of the fragment.",
    "The short {noun} {B} is a contiguous piece of {A}. Where does it begin? Count {unit} from 1.",
    "Find where {B} occurs inside {A} and give the starting position (1-based).",
    "{B} matches a stretch of {A} exactly. At which {unit_sg} does that stretch start, counting from 1?",
    "Locate the fragment {B} within {A}: report its 1-based start position.",
    "At what position of {A} does the excerpt {B} begin? Use 1-based counting.",
    "The fragment {B} appears once in {A}. Give the position of its first {unit_sg}, 1-based.",
    "Where inside {A} does {B} start? Answer with the 1-based position.",   # heldout tail (2)
    "Report the 1-based index at which {B} begins inside {A}.",
]
LOCATE_IDX = [
    "{B} is a fragment cut out of {A}. At which index of {A} does it start? The Index line labels {A}.",
    "{B} was extracted from {A}. Give the index where the fragment starts; the Index values refer to {A}.",
    "The short {noun} {B} is a contiguous piece of {A}. At which index does it begin?",
    "Find where {B} occurs inside {A} and give its starting index from the Index line.",
    "{B} matches a stretch of {A} exactly. Report the index at which that stretch starts.",
    "Locate the fragment {B} within {A}: report the index of its first {unit_sg}.",
    "At what index of {A} does the excerpt {B} begin?",
    "The fragment {B} appears once in {A}. Give the index of its first {unit_sg}.",
    "Where inside {A} does {B} start? Answer with its index.",   # heldout tail (2)
    "Report the index at which {B} begins inside {A}.",
]
CONT_MATCH = [
    "One of the labelled candidate {noun_pl} is the true continuation of {A}. Which one?",
    "Which candidate continues {A} correctly?",
    "Exactly one of the candidates follows {A} naturally. Identify it.",
    "Pick the candidate {noun} that is the real continuation of {A}.",
    "Which of the labelled {noun_pl} comes next after {A}?",
    "Choose the candidate that matches the future of {A}.",
    "Among the candidates, which one is how {A} actually continues?",
    "Select the true continuation of {A} from the candidates.",
    "Which labelled candidate extends {A} correctly?",            # heldout tail (2)
    "Identify the candidate that genuinely follows {A}.",
]
CONT_MATCH_GEN = [
    "One of the labelled candidate {noun_pl} is the true continuation of {A}. Output that {noun}.",
    "Exactly one candidate follows {A} naturally. Write out that candidate.",
    "Find the candidate that continues {A} correctly and output it.",
    "Output the {noun} among the candidates that is the real continuation of {A}.",
    "Pick the true continuation of {A} and reproduce it as your answer.",
    "Write out the candidate that matches the future of {A}.",    # heldout tail (2)
    "Reproduce the candidate {noun} that genuinely follows {A}.",
]
# multi_qa property clauses are picked by the BUILDER (fact-side); the instruction
# frames take the clause as a slot so language and facts stay separated.
MULTI_QA = [
    "Which {noun} {prop}? ",
    "Among the {n} {noun_pl}, which one {prop}?",
    "Identify the {noun} that {prop}.",
    "Which of the {noun_pl} {prop}?",
    "Pick the {noun} that {prop}.",
    "Of the {n} {noun_pl} shown, which {prop}?",
    "Which one of these {noun_pl} {prop}?",
    "Find the {noun} that {prop}.",
    "Tell me which {noun} {prop}.",                               # heldout tail (2)
    "Point out the {noun} that {prop}.",
]
MULTI_QA_GEN = [
    "Output the {noun} that {prop}.",
    "Write out the {noun} that {prop}.",
    "Reproduce the {noun} that {prop}, exactly as given.",
    "Find the {noun} that {prop} and output it unchanged.",
    "Copy the {noun} that {prop} as your answer.",                # heldout tail (2)
    "Return the {noun} that {prop}.",
]

# property clauses (fact slots filled by builder; clause text is fixed grammar "which ~ {prop}")
PROP_CLAUSES = {
    "spike": "contains sudden spikes",
    "no_spike": "is free of spikes",
    "higher_var": "shows the strongest fluctuations",
    "lower_var": "is the calmest",
    "higher_mean": "sits at the highest level overall",
    "lower_mean": "sits at the lowest level overall",
    "shorter_period": "repeats with the shortest period",
    "longer_period": "repeats with the longest period",
    "rising": "rises overall",
    "falling": "falls overall",
    "periodic": "shows a repeating cycle",
    "has_shift": "contains an abrupt level shift",
}

# ---------------------------------------------------------------- answer frames (narrow)
ANS_TS = [
    "Here it is:",
    "Here is the {noun}:",
    "This is the requested {noun}:",
    "Output:",                                     # heldout tail (1)
]
ANS_TWO_PARTS = [
    "Here are the two parts.",
    "The two segments are below.",
    "Split as requested.",                         # heldout tail (1)
]
ANS_LABEL = [
    "{answer}",
    "{answer}.",
    "The answer is {answer}.",
    "It is {answer}.",                             # heldout tail (1)
]
ANS_NUMBER = [
    "{answer}",
    "{answer}.",
    "The answer is {answer}.",
    "It is {answer}.",                             # heldout tail (1)
]
ANS_LABEL_SENT = [
    "{Ref}.",
    "The correct one is {Ref}.",
    "It is {Ref}.",
    "That would be {Ref}.",                        # heldout tail (1)
]


# ---------------------------------------------------------------- assembly helpers
_PLURAL = {"series": "series", "time series": "time series",
           "sequence": "sequences", "signal": "signals",
           "data series": "data series", "history": "histories",
           "measurement series": "measurement series"}
_SINGULAR = {"points": "point", "values": "value", "steps": "step",
             "observations": "observation", "entries": "entry"}
_NUMWORD = {2: "two", 3: "three", 4: "four", 5: "five"}


def numword(n: int) -> str:
    return _NUMWORD.get(n, str(n))


def _lex(rng, slots: dict) -> dict:
    s = dict(slots)
    noun = str(rng.choice(NOUNS))
    unit = str(rng.choice(UNITS))
    s.setdefault("noun", noun)
    s.setdefault("noun_pl", _PLURAL[noun])
    s.setdefault("unit", unit)
    s.setdefault("unit_sg", _SINGULAR[unit])
    s.setdefault("unit_ref", str(rng.choice(["point", "position", "step"])))
    return s


def opener(rng, n_blocks: int, layout: str = "text_first", heldout: bool = False) -> str:
    return _pick(_opener_pool(n_blocks, layout), rng, heldout)


def directive(rng, kind_: str, heldout: bool = False) -> str:
    pool = {"label": DIR_LABEL, "number": DIR_NUMBER, "sentence": DIR_SENTENCE,
            "date": DIR_DATE}[kind_]
    return _pick(pool, rng, heldout)


def instruction(task_pool: list[str], rng, slots: dict, heldout: bool = False) -> str:
    s = _lex(rng, slots)
    return assert_english(_pick(task_pool, rng, heldout).format(**s).strip())


def compose_user(rng, task_pool: list[str], slots: dict, n_blocks: int,
                 answer_kind: str | None = None, use_directive: bool = False,
                 layout: str = "text_first", heldout: bool = False) -> str:
    """[opener?] [instruction] [directive?] — block placement is the builder's job;
    this returns only the text portion(s) around the blocks.  One lexical draw is
    SHARED by opener and instruction so the noun never flips mid-prompt.
    Couplings owned by the BUILDER: use_directive (a "label only" directive must force
    a bare-label answer) and layout (opener wording says below/above accordingly)."""
    n = numword(n_blocks)
    s = _lex(rng, {**slots, "n": n, "n_cap": n.capitalize()})
    parts = []
    if rng.random() < OPENER_P:
        parts.append(assert_english(
            _pick(_opener_pool(n_blocks, layout), rng, heldout).format(**s)))
    parts.append(assert_english(_pick(task_pool, rng, heldout).format(**s).strip()))
    if use_directive:
        assert answer_kind is not None
        parts.append(directive(rng, answer_kind, heldout))
    return " ".join(parts)


def answer(rng, pool: list[str], slots: dict, heldout: bool = False) -> str:
    s = _lex(rng, slots)
    return assert_english(_pick(pool, rng, heldout).format(**s).strip())
