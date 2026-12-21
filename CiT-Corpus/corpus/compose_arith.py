"""Language pools for the arithmetic / value-readout tasks.

Assembly reuses `compose_reason` (openers / directive sentences / label styles / answer
frames) -- this module only contributes the instruction pools and task-specific answer
frames.  Templates are complete sentences with slots; the last entries of each pool are the
held-out tail; facts ({c}, {k}, {t}, {q}, {n} etc.) are injected by the builder.
"""
from __future__ import annotations

ADD_C = [
    "Add {c} to every {unit_sg} of this {noun} and output the result.",
    "Shift the whole {noun} up by {c} and write out the shifted series.",
    "Increase each value of the {noun} by {c}; give the resulting {noun}.",
    "Output this {noun} with {c} added to every value.",
    "Raise the entire {noun} by {c} and return it.",
    "Produce the series obtained by adding {c} to each {unit_sg}.",
    "Move every value up by {c} and output the new {noun}.",
    "Translate this {noun} upward by {c}.",
    "Give the {noun} after adding {c} everywhere.",           # heldout tail (2)
    "Write out the {noun} shifted up by {c}.",
]
SUB_C = [
    "Subtract {c} from every {unit_sg} of this {noun} and output the result.",
    "Shift the whole {noun} down by {c} and write out the shifted series.",
    "Decrease each value of the {noun} by {c}; give the resulting {noun}.",
    "Output this {noun} with {c} subtracted from every value.",
    "Lower the entire {noun} by {c} and return it.",
    "Produce the series obtained by subtracting {c} from each {unit_sg}.",
    "Move every value down by {c} and output the new {noun}.",
    "Translate this {noun} downward by {c}.",
    "Give the {noun} after subtracting {c} everywhere.",      # heldout tail (2)
    "Write out the {noun} shifted down by {c}.",
]
MUL_K = [
    "Multiply every {unit_sg} of this {noun} by {k} and output the result.",
    "Scale the whole {noun} by a factor of {k} and write it out.",
    "Output this {noun} with each value multiplied by {k}.",
    "Amplify the {noun} {k} times and return the amplified series.",
    "Produce the series obtained by multiplying each value by {k}.",
    "Stretch every value of this {noun} by a factor of {k}.",
    "Give the {noun} scaled by {k}.",                          # heldout tail (2)
    "Write out the {noun} with all values times {k}.",
]

MUL_PCT = [
    "Take this {noun} and {dir} every value by {p} percent. Output the result.",
    "{dir_cap} the series by {p}%: output the transformed {noun}.",
    "Output this {noun} with each value {dir}d by {p} percent.",
    "Apply a {p}% {dir} to every value of the {noun} and output it.",
    "Every point should be {dir}d by {p}%. Give the resulting series.",
    "Scale the {noun}: a {p} percent {dir} on all values. Output it.",
    "Adjust each value {dir_word} by {p}% and output the series.",
    "Produce the {noun} after a uniform {p}% {dir}.",           # heldout tail (2)
    "Output the series with all values {dir}d by {p} percent.",
]
NEGATE = [
    "Negate this {noun}: flip the sign of every value and output the result.",
    "Output the mirror image of this {noun} across zero.",
    "Multiply every value by -1 and write out the series.",
    "Flip this {noun} about the zero line and return it.",
    "Produce the sign-flipped version of the {noun}.",
    "Reflect the {noun} across zero and output it.",           # heldout tail (2)
    "Give this {noun} with every value negated.",
]
SERIES_ADD = [
    "Add the two {noun_pl} point by point and output the sum series.",
    "Output the pointwise sum of {A} and {B}.",
    "Compute {A} plus {B}, value by value, and write out the result.",
    "Sum the two {noun_pl} elementwise and return the resulting {noun}.",
    "Produce the series whose values are {A} and {B} added together.",
    "Give the pointwise total of the two {noun_pl}.",          # heldout tail (2)
    "Write out {A} + {B}, computed per {unit_sg}.",
]
SERIES_SUB = [
    "Subtract {B} from {A} point by point and output the difference series.",
    "Output the pointwise difference {A} minus {B}.",
    "Compute {A} - {B}, value by value, and write out the result.",
    "Take {B} away from {A} elementwise and return the resulting {noun}.",
    "Produce the series whose values are {A} minus {B}.",
    "Give the pointwise difference of the two {noun_pl}, first minus second.",   # heldout tail (2)
    "Write out {A} - {B}, computed per {unit_sg}.",
]
READOUT = {
    "max": [
        "What is the maximum value of this {noun}?",
        "Report the highest value this {noun} reaches.",
        "Give the peak value of the {noun}.",
        "What is the largest value in the series?",            # heldout tail (2)
        "State the maximum of this {noun}.",
    ],
    "min": [
        "What is the minimum value of this {noun}?",
        "Report the lowest value this {noun} reaches.",
        "Give the bottom value of the {noun}.",
        "What is the smallest value in the series?",           # heldout tail (2)
        "State the minimum of this {noun}.",
    ],
    "last": [
        "What is the final value of this {noun}?",
        "Report the last value of the series.",
        "Give the value at the very end of the {noun}.",
        "What value does the {noun} end on?",                  # heldout tail (2)
        "State the most recent value of this {noun}.",
    ],
    "mean": [
        "What is the average value of this {noun}?",
        "Report the mean of the series.",
        "Give the average level of the {noun}.",
        "What is the mean value of this {noun}?",              # heldout tail (2)
        "State the average of this {noun}.",
    ],
}
THRESHOLD = [
    "At which index does this {noun} first exceed {t}? Use the Index values given.",
    "Find the first {unit_sg} where the value goes above {t} and give its index.",
    "Where does the {noun} first rise above {t}? Answer with the index.",
    "Give the index of the first value greater than {t}.",
    "The {noun} crosses {t} at some point. Report the first index above {t}.",
    "Locate the first {unit_sg} exceeding {t} and state its index.",   # heldout tail (2)
    "At what index does the value first pass {t}?",
]
ANS_ARITH_TS = [
    "Here is the result:",
    "Computed:",
    "The resulting series:",
    "Result:",                                                 # heldout tail (1)
]
ANS_VALUE = [
    "{answer}",
    "{answer}.",
    "It is {answer}.",
    "The value is {answer}.",                                  # heldout tail (1)
]

# -- value_readout question forms over an Index / date channel ---------------------------
READOUT_IDX = [
    "What is the value at index {P}?",
    "Read off the value at index {P} of this {noun}.",
    "At index {P}, what does the {noun} read?",
    "Give the value recorded at index {P}.",
    "Report the {noun}'s value at index {P}.",
    "Look up index {P} and state its value.",
    "What value sits at index {P}?",                            # heldout tail (2)
    "State the value at index {P}.",
]
READOUT_ARGIDX = [
    "At which index does the {noun} reach its {ext}?",
    "Find the index of the {ext} value.",
    "Which index holds the {ext} of this {noun}?",
    "Report the index where the {ext} occurs.",
    "Where (by index) is the {noun}'s {ext}?",
    "Locate the {ext}: give its index.",
    "The {ext} value falls at which index?",                    # heldout tail (2)
    "Give the index of the {ext}.",
]
READOUT_RANGE = [
    "Over indices {A} through {B}, what is the {agg} of this {noun}?",
    "Compute the {agg} of the values from index {A} to index {B}.",
    "For the stretch between indices {A} and {B} (inclusive), report the {agg}.",
    "What is the {agg} across indices {A}-{B}?",
    "Restrict to indices {A}..{B} and give the {agg}.",
    "Between index {A} and index {B}, find the {agg}.",
    "Take indices {A} to {B}: what is their {agg}?",            # heldout tail (2)
    "Report the {agg} over indices {A} to {B}.",
]
READOUT_DATE = [
    "What is the value on {D}?",
    "Read off the {noun}'s value recorded at {D}.",
    "On {D}, what does the {noun} read?",
    "Give the value for {D}.",
    "Report the measurement taken at {D}.",
    "Look up {D} and state the value.",
    "What was recorded on {D}?",                                # heldout tail (2)
    "State the value at {D}.",
]
READOUT_DATEOFF = [
    "What is the value {off} after {D}?",
    "Starting from {D}, move {off} forward: what value is there?",
    "Report the value recorded {off} later than {D}.",
    "{off_cap} after {D}, what does the {noun} read?",
    "Find the entry {off} past {D} and give its value.",
    "What value appears {off} beyond {D}?",                     # heldout tail (2)
    "Give the value {off} after {D}.",
]
READOUT_DATEARG = [
    "On which date does the {noun} reach its {ext}?",
    "Find the date of the {ext} value.",
    "When (by date) does the {ext} occur?",
    "Report the date carrying the {ext}.",
    "Which date holds the {noun}'s {ext}?",
    "The {ext} falls on which date?",                           # heldout tail (2)
    "Give the date of the {ext}.",
]
READOUT_DATERANGE = [
    "Between {D1} and {D2} (inclusive), what is the {agg}?",
    "Compute the {agg} of the values from {D1} to {D2}.",
    "Over the span {D1} through {D2}, report the {agg}.",
    "What is the {agg} for the period {D1} to {D2}?",
    "Restrict to {D1}..{D2} and give the {agg}.",               # heldout tail (2)
    "Report the {agg} between {D1} and {D2}.",
]
ANS_DATE = [
    "It falls on {answer}.", "The date is {answer}.", "That occurs on {answer}.",
    "{answer}.", "On {answer}.",                                # heldout tail (2)
    "The answer is {answer}.",
]
