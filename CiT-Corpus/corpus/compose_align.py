"""Compositional language for the single-series waveform tasks (`generate_legacy`).

Same machinery as `compose_rsn`: [optional opener] + [task sentence pool] x lexical
slots, deterministic from the caller's rng, English-gated, last entries of each pool
reserved as the held-out tail.  FACTS NEVER COME FROM LANGUAGE: waveform names, noise
classes, statistics, periods are computed by the generator and injected as slots.
"""
from __future__ import annotations


from corpus.templates import assert_english
from corpus.compose_rsn import _pick, NOUNS, UNITS

OPENER_P = 0.35
VOWELS = "aeiou"


def art(name: str) -> str:
    return f"an {name}" if name[0].lower() in VOWELS else f"a {name}"


NOISE_DESC = {          # noise class -> natural clause
    "clean": "no significant noise",
    "smooth": "mild random fluctuations",
    "noisy": "heavy random noise",
    "positive spike": "occasional upward spikes",
    "negative spike": "occasional downward spikes",
    "positive-and-negative spike": "spikes in both directions",
}

# ---------------------------------------------------------------- openers (task-agnostic)
# For tasks whose USER turn shows one TS block.  No point counts: openers stay
# builder-independent.  gen_* (no input TS) and mask_recovery (two labelled blocks)
# do not take openers.
OPEN_TEXT = [
    "Here is a {noun} I recorded.",
    "Consider the following {noun}.",
    "You are given a {noun}.",
    "Below is a {noun} to analyze.",
    "Take a look at this {noun}.",
    "The following {noun} comes from a measurement session.",
    "I have a {noun} for you.",
    "Here is one {noun}.",
    "Inspect the {noun} below.",                     # heldout tail (2)
    "A single {noun} follows.",
]
OPEN_TS = [
    "You have just read a {noun}.",
    "That was a single {noun}.",
    "The data above is one {noun}.",
    "Above is a {noun} from a recording.",
    "Consider the {noun} above.",                    # heldout tail (2)
    "The {noun} above is the input.",
]
OPENER_TASKS = {"caption_waveform", "caption_stat", "caption_noise", "caption_full",
                "caption_composite", "periodicity", "yflip", "treverse",
                "noising", "denoising", "denoise_repair", "denoise_span",
                "denoise_span_idx", "context_forecasting"}

# ---------------------------------------------------------------- instruction pools
CAP_WAVE_TEXT = [
    "What kind of pattern does this {noun} follow? Name the waveform.",
    "Identify the waveform shape of this {noun}.",
    "Look at this {noun} and state which pattern family it belongs to.",
    "Classify the shape of the following {noun}.",
    "Which waveform best describes this {noun}?",
    "What is the underlying shape of this {noun}?",
    "Determine the pattern type of this {noun}.",
    "State the waveform category of the following {noun}.",
    "From its shape alone, what pattern is this {noun}?",
    "Give the name of the pattern this {noun} traces.",
    "Name the underlying pattern of this {noun}.",       # heldout tail (2)
    "Tell me the waveform type of this {noun}.",
]
CAP_WAVE_TS = [
    "What waveform does the {noun} above follow?",
    "Identify the pattern of the {noun} you just read.",
    "Which shape family does that {noun} belong to?",
    "State its waveform category.",
    "What pattern does it trace?",
    "Determine the pattern type of the {noun} above.",
    "From the shape alone, name the pattern.",
    "Give the waveform name for the series above.",
    "Name the waveform of the {noun} above.",            # heldout tail (2)
    "Classify the pattern shown above.",
]
CAP_STAT_TEXT = [
    "Summarize the statistics of this {noun}.",
    "Report the mean, standard deviation, minimum and maximum of this {noun}.",
    "Give a numerical summary of the following {noun}.",
    "What are the basic statistics of this {noun}?",
    "Provide the summary statistics for this {noun}.",
    "State the mean, spread and range of the following {noun}.",
    "Quantify this {noun}: average, deviation, and extremes.",
    "What are the mean, std, min and max of this {noun}?",
    "Give me the headline numbers for this {noun}.",
    "Work out the summary statistics of this {noun}.",
    "Describe this {noun} in numbers: mean, spread and range.",   # heldout tail (2)
    "Compute the summary statistics of this {noun}.",
]
CAP_STAT_TS = [
    "Summarize the statistics of the {noun} above.",
    "What are its mean, standard deviation and range?",
    "Give the numerical summary of that {noun}.",
    "State its mean, spread and extremes.",
    "Quantify the series above: average, deviation, range.",
    "Provide its summary statistics.",
    "What are the headline numbers for the {noun} above?",
    "Give me its mean, std, min and max.",
    "Report its basic statistics.",                      # heldout tail (2)
    "Describe the {noun} above in numbers.",
]
CAP_NOISE_TEXT = [
    "What kind of noise does this {noun} carry? Describe it.",
    "Characterize the noise in this {noun}.",
    "Describe the fluctuations riding on this {noun}.",
    "Assess the noise content of the following {noun}.",
    "What type of disturbance affects this {noun}?",
    "Judge the noise level and type of this {noun}.",
    "Describe the kind of corruption present in this {noun}.",
    "Is this {noun} clean or noisy? Say what kind of noise, if any.",
    "Classify the noise present in the following {noun}.",
    "What sort of fluctuations does this {noun} exhibit?",
    "How noisy is this {noun}, and in what way?",            # heldout tail (2)
    "Identify the type of noise present in this {noun}.",
]
CAP_NOISE_TS = [
    "What kind of noise does the {noun} above carry?",
    "Characterize its noise.",
    "Describe the fluctuations in that {noun}.",
    "Assess its noise content.",
    "What type of disturbance affects it?",
    "Is it clean or noisy? Describe the noise, if any.",
    "Classify the noise present above.",
    "What sort of fluctuations does it exhibit?",
    "Assess the noise content of the {noun} above.",         # heldout tail (2)
    "Identify the noise type present above.",
]
CAP_FULL_TEXT = [
    "Give a full description of this {noun}: its shape, its noise, and its statistics.",
    "Describe this {noun} completely, covering pattern, noise and numbers.",
    "Provide a comprehensive caption for this {noun} -- waveform, noise and summary statistics.",
    "Characterize this {noun} in full: what shape, what noise, what values.",
    "Describe everything about this {noun}: form, fluctuations and figures.",
    "Give the complete picture of this {noun} -- pattern type, noise type, and statistics.",
    "Fully annotate this {noun}: identify the waveform, the noise, and the key numbers.",
    "Write a thorough description of this {noun}, from shape to statistics.",
    "Break this {noun} down: what pattern, what noise, what numbers.",
    "Cover this {noun} end to end: waveform, disturbance, and summary values.",
    "Write a complete description of the following {noun}.",   # heldout tail (2)
    "Summarize everything about this {noun}: form, fluctuations and figures.",
]
CAP_FULL_TS = [
    "Give a full description of the {noun} above: shape, noise and statistics.",
    "Describe it completely -- pattern, noise and numbers.",
    "Provide a comprehensive caption for that {noun}.",
    "Cover it end to end: waveform, disturbance, and summary values.",
    "Fully annotate the series above: waveform, noise, key numbers.",
    "Break it down: what pattern, what noise, what numbers.",
    "Give the complete picture of the {noun} above.",
    "Write a thorough description of it, from shape to statistics.",
    "Characterize the {noun} above in full.",                 # heldout tail (2)
    "Summarize everything about it: form, fluctuations and figures.",
]
PERIOD_TEXT = [
    "Is this {noun} periodic? If so, state the period in {unit}.",
    "Report whether this {noun} repeats, and the cycle length if it does.",
    "Analyze this {noun} for periodic structure.",
    "Does this {noun} have a repeating cycle? Give the period if any.",
    "Decide whether the following {noun} is periodic, and give its period if so.",
    "Look for repetition in this {noun}; report the cycle length in {unit} if present.",
    "Judge the periodicity of this {noun}.",
    "Does this {noun} repeat itself at a fixed interval? If yes, how many {unit}?",
    "Assess whether this {noun} is cyclic and quantify the cycle if it is.",
    "Test this {noun} for a stable repeating period.",
    "Determine the periodicity of the following {noun}.",   # heldout tail (2)
    "Check this {noun} for a repeating pattern and report its period.",
]
PERIOD_TS = [
    "Is the {noun} above periodic? If so, give the period in {unit}.",
    "Does it repeat? State the cycle length if any.",
    "Analyze the {noun} above for periodicity.",
    "Judge whether it is cyclic and give the period if so.",
    "Does it repeat at a fixed interval? How many {unit}?",
    "Look for repetition above and quantify the cycle if present.",
    "Assess its periodicity.",
    "Test it for a stable repeating period.",
    "Report whether that {noun} has a repeating cycle.",    # heldout tail (2)
    "Determine its periodicity.",
]
GEN_FULL = [
    "Generate {art_pattern} {noun} of {n} {unit} with {noise_clause}, values roughly between {vlo} and {vhi}.",
    "Create a {n}-point {noun} following {art_pattern} pattern with {noise_clause}; keep the values roughly between {vlo} and {vhi}.",
    "Produce {art_pattern} signal of {n} {unit}, {noise_clause}, in the approximate range {vlo} to {vhi}.",
    "Synthesize a {noun} of {n} {unit}: {art_pattern} shape, {noise_clause}, values around {vlo} to {vhi}.",
    "Write out {art_pattern} {noun}, {n} {unit} long, carrying {noise_clause}, spanning roughly {vlo} to {vhi}.",
    "Give me a {n}-point {noun} with {art_pattern} shape and {noise_clause}, staying within about {vlo} to {vhi}.",
    "Construct {art_pattern} series of {n} {unit} with {noise_clause}; values should sit between roughly {vlo} and {vhi}.",
    "Simulate a {noun} of {n} {unit} shaped as {art_pattern} pattern, with {noise_clause}, ranging about {vlo} to {vhi}.",
    "Emit {art_pattern} {noun} of {n} {unit} showing {noise_clause}, roughly in the {vlo} to {vhi} band.",
    "Build a {n}-point {noun}: {art_pattern} form, {noise_clause}, approximate range {vlo} to {vhi}.",
    "I need {art_pattern} {noun}, {n} {unit} long, with {noise_clause}, ranging roughly from {vlo} to {vhi}.",   # heldout tail (2)
    "Make a {n}-point {noun} shaped like {art_pattern} pattern with {noise_clause}, values near {vlo}..{vhi}.",
]
GEN_WAVE = [
    "Generate {art_pattern} {noun} of {n} {unit}, values roughly between {vlo} and {vhi}.",
    "Create a {n}-point {noun} following {art_pattern} pattern, in the approximate range {vlo} to {vhi}.",
    "Produce {art_pattern} signal of {n} {unit} with values around {vlo} to {vhi}.",
    "Synthesize a {noun} of {n} {unit} shaped as {art_pattern} pattern, ranging roughly from {vlo} to {vhi}.",
    "Write out {art_pattern} {noun}, {n} {unit} long, spanning roughly {vlo} to {vhi}.",
    "Give me a {n}-point {noun} with {art_pattern} shape, staying within about {vlo} to {vhi}.",
    "Construct {art_pattern} series of {n} {unit}; values should sit between roughly {vlo} and {vhi}.",
    "Simulate a clean {noun} of {n} {unit} following {art_pattern} pattern, range about {vlo} to {vhi}.",
    "Emit {art_pattern} {noun} of {n} {unit}, roughly in the {vlo} to {vhi} band.",
    "Build a {n}-point {noun} with {art_pattern} form, approximate range {vlo} to {vhi}.",
    "I need {art_pattern} {noun}, {n} {unit} long, values near {vlo}..{vhi}.",   # heldout tail (2)
    "Make a {n}-point {noun} with {art_pattern} shape in the range {vlo} to {vhi}.",
]
GEN_CONST = [       # constant pattern: a range statement would be degenerate
    "Generate a constant {noun} of {n} {unit}, holding a level near {v}{noise_suffix}.",
    "Create a {n}-point {noun} that stays flat around {v}{noise_suffix}.",
    "Produce a constant signal of {n} {unit} at a value near {v}{noise_suffix}.",
    "Give me a flat {noun}, {n} {unit} long, sitting at about {v}{noise_suffix}.",
    "Write out a {n}-point {noun} holding steady near {v}{noise_suffix}.",
    "Construct a level {noun} of {n} {unit} around {v}{noise_suffix}.",
    "Emit a constant {noun} of {n} {unit} near {v}{noise_suffix}.",
    "Build a {n}-point series pinned close to {v}{noise_suffix}.",
    "Synthesize a flat {noun} of {n} {unit} around {v}{noise_suffix}.",   # heldout tail (2)
    "Make a {n}-point constant {noun} near {v}{noise_suffix}.",
]
YFLIP_TEXT = [
    "Flip this {noun} upside down within its value range and output the result.",
    "Produce the vertical mirror of this {noun}, keeping it inside its original range.",
    "Turn this {noun} upside down: high points become low and vice versa, within the same range.",
    "Output the vertically flipped version of this {noun}.",
    "Swap this {noun}'s highs and lows -- mirror it vertically inside its own range.",
    "Reflect this {noun} about the midline of its range and return the result.",
    "Give the upside-down counterpart of this {noun}, occupying the same value band.",
    "Vertically invert this {noun} within its range and output the series.",
    "Exchange peaks for troughs in this {noun}, staying inside its original band.",
    "Return this {noun} mirrored top-to-bottom within its own range.",
    "Mirror this {noun} top-to-bottom inside its own range and return the result.",   # heldout tail (2)
    "Invert this {noun} vertically within its range and give the flipped series.",
]
YFLIP_TS = [
    "Flip the {noun} above upside down within its range and output the result.",
    "Give the vertical mirror of that {noun}, inside its original value range.",
    "Turn it upside down -- peaks become dips -- and return the series.",
    "Reflect it about the midline of its range and output the result.",
    "Swap its highs and lows and return the mirrored series.",
    "Vertically invert it within its range.",
    "Give its upside-down counterpart, in the same value band.",
    "Exchange its peaks for troughs and output the result.",
    "Output the vertically flipped version of the {noun} above.",     # heldout tail (2)
    "Mirror it top-to-bottom within its range and output the result.",
]
TREV_TEXT = [
    "Reverse this {noun} in time and output the result.",
    "Play this {noun} backwards: output it from last {unit} to first.",
    "Output the time-reversed version of this {noun}.",
    "Flip this {noun} left-to-right along the time axis and return it.",
    "Rewind this {noun}: emit its {unit} in the opposite order.",
    "Give this {noun} in back-to-front order.",
    "Invert the time direction of this {noun} and output the series.",
    "Read this {noun} from the end to the beginning and write it out.",
    "Output this {noun} with its time axis reversed.",
    "Produce the reversed-in-time copy of this {noun}.",
    "Return this {noun} in reverse chronological order.",     # heldout tail (2)
    "Mirror this {noun} along the time axis and output the result.",
]
TREV_TS = [
    "Reverse the {noun} above in time and output the result.",
    "Play it backwards: last {unit} first.",
    "Output its time-reversed version.",
    "Flip that {noun} along the time axis and return it.",
    "Rewind it and emit the {unit} in opposite order.",
    "Give it back-to-front.",
    "Invert its time direction and output the series.",
    "Write it out from the end to the beginning.",
    "Flip that {noun} along the time axis and return it in full.",    # heldout tail (2)
    "Return the {noun} above in reverse order.",
]
NOISING_TEXT = [
    "Add {noise_desc} to this {noun} and output the noisy series.",
    "Corrupt this {noun} with {noise_desc} and return the result.",
    "Inject {noise_desc} into the following {noun} and output it.",
    "Overlay {noise_desc} on this {noun} and give the resulting series.",
    "Perturb this {noun} with {noise_desc} and write out the result.",
    "Degrade this {noun} by adding {noise_desc}; output the degraded series.",
    "Superimpose {noise_desc} onto this {noun} and return it.",
    "Give a version of this {noun} carrying {noise_desc}.",
    "Roughen this {noun} with {noise_desc} and output the outcome.",
    "Produce this {noun} as it would look with {noise_desc}.",
    "Take this {noun} and contaminate it with {noise_desc}.",   # heldout tail (2)
    "Apply {noise_desc} to this {noun} and output the corrupted version.",
]
NOISING_TS = [
    "Add {noise_desc} to the {noun} above and output the noisy series.",
    "Corrupt it with {noise_desc} and return the result.",
    "Inject {noise_desc} into that {noun} and output it.",
    "Perturb it with {noise_desc} and write out the result.",
    "Superimpose {noise_desc} onto it and return the series.",
    "Give a version of it carrying {noise_desc}.",
    "Degrade it with {noise_desc} and output the result.",
    "Produce it as it would look with {noise_desc}.",
    "Overlay {noise_desc} on the {noun} above.",              # heldout tail (2)
    "Apply {noise_desc} to it and output the corrupted version.",
]
DENOISING_TEXT = [
    "Remove the noise from this {noun} and output the clean underlying series.",
    "Denoise this {noun}: recover the smooth signal beneath the fluctuations.",
    "Strip the noise off the following {noun} and return the clean series.",
    "Extract the underlying clean signal from this noisy {noun}.",
    "Suppress the noise in this {noun} and output what remains.",
    "Recover the noise-free version of this {noun}.",
    "Peel the disturbances off this {noun} and return the underlying curve.",
    "Estimate the clean signal hidden in this {noun} and output it.",
    "Take the noise out of this {noun} and give the smooth series.",
    "Restore this {noun} to its clean form.",
    "Clean this {noun} up: output it with the noise removed.",   # heldout tail (2)
    "Filter the noise out of this {noun} and give the underlying series.",
]
DENOISING_TS = [
    "Remove the noise from the {noun} above and output the clean series.",
    "Denoise it: recover the smooth signal underneath.",
    "Strip the noise off that {noun} and return the clean version.",
    "Suppress its noise and output what remains.",
    "Recover its noise-free version.",
    "Estimate the clean signal hidden in it and output it.",
    "Take the noise out and give the smooth series.",
    "Restore it to its clean form.",
    "Extract the clean underlying signal from the {noun} above.",   # heldout tail (2)
    "Output it with the noise removed.",
]
CTXFC_TEXT = [
    "Describe the pattern of this {noun}, then continue it for {n} more {unit}.",
    "What pattern does this {noun} follow? State it and forecast the next {n} {unit}.",
    "Analyze this {noun} and extend it by {n} {unit}, explaining the shape first.",
    "Identify the waveform, then predict the following {n} {unit}.",
    "Say what shape this {noun} has, then roll it forward {n} {unit}.",
    "Name the pattern and noise of this {noun}, then produce its next {n} {unit}.",
    "Characterize this {noun} briefly, then generate the {n} {unit} that come next.",
    "Read this {noun}, describe it, and forecast {n} more {unit}.",
    "State the shape of this {noun} and then let it run for another {n} {unit}.",
    "Diagnose the pattern first, then continue this {noun} for {n} {unit}.",
    "First describe this {noun}, then generate its next {n} {unit}.",   # heldout tail (2)
    "Explain the shape of this {noun} and continue the series for {n} {unit}.",
]
CTXFC_TS = [
    "Describe the pattern of the {noun} above, then continue it for {n} more {unit}.",
    "State what pattern it follows and forecast its next {n} {unit}.",
    "Explain the shape above, then extend the series by {n} {unit}.",
    "Say what shape it has, then roll it forward {n} {unit}.",
    "Name its pattern and noise, then produce the next {n} {unit}.",
    "Characterize it briefly, then generate the {n} {unit} that come next.",
    "Describe it and forecast {n} more {unit}.",
    "Diagnose the pattern first, then continue for {n} {unit}.",
    "Identify that waveform and predict the following {n} {unit}.",     # heldout tail (2)
    "Describe it, then generate the next {n} {unit}.",
]
MASKREC_TEXT = [
    "The middle {m} {unit} of this {noun} are missing. Using the front and back segments, reconstruct the missing middle.",
    "A gap of {m} {unit} sits between these two segments of one {noun}. Fill in the middle so the pieces connect.",
    "These are the beginning and end of a single {noun}; the {m} {unit} between them were lost. Recover them.",
    "Reconstruct the {m} missing {unit} that bridge the front segment to the back segment.",
    "One {noun} was cut into two pieces with {m} {unit} dropped in between. Generate the dropped middle.",
    "Between the front and back parts below, {m} {unit} are absent. Produce them.",
    "Join these two fragments of a {noun} by reconstructing the {m} {unit} between them.",
    "The middle section ({m} {unit}) of this {noun} was lost; rebuild it from the surrounding context.",
    "Two pieces of one {noun} are given. Produce the {m} {unit} that belong in between.",   # heldout tail (2)
    "Connect the two segments by generating the {m} missing middle {unit}.",
]
MASKREC_TS = [
    "The two segments above are the start and end of one {noun}; its middle {m} {unit} are missing. Reconstruct them.",
    "Fill in the {m} {unit} missing between the two segments above.",
    "Recover the {m}-point gap between the front and back segments shown above.",
    "Generate the dropped middle of {m} {unit}.",
    "Join the two fragments above by producing the {m} {unit} between them.",
    "Rebuild the lost middle section ({m} {unit}) from the surrounding context.",
    "Produce the middle {m} {unit} that connect those two pieces.",   # heldout tail (2)
    "Bridge the two segments above with the missing {m} {unit}.",
]

# ---------------------------------------------------------------- answer pools
# Every waveform sentence keeps a NOUN after {art_pattern}: several waveform names are
# adjectives (convex, concave, constant), so "is a convex." would be ungrammatical.
WAVE_SENT = [
    "The waveform follows {art_pattern} pattern.",
    "This is {art_pattern} pattern.",
    "The series traces {art_pattern} shape.",
    "It follows {art_pattern} curve.",
    "The shape here is {art_pattern} pattern.",
    "This series takes the form of {art_pattern} curve.",
    "What you see is {art_pattern} pattern.",
    "The underlying form is {art_pattern} shape.",
    "The underlying pattern is {art_pattern} one.",      # heldout tail (2)
    "Its shape is that of {art_pattern} pattern.",
]
STAT_SENT = [
    "The mean is {mean} with a standard deviation of {std}; values range from {vmin} to {vmax}.",
    "Mean: {mean}, std: {std}, minimum: {vmin}, maximum: {vmax}.",
    "It averages {mean} (std {std}), ranging between {vmin} and {vmax}.",
    "Values lie between {vmin} and {vmax}, with mean {mean} and standard deviation {std}.",
    "On average it sits at {mean}, deviating by {std}, between {vmin} and {vmax}.",
    "The series spans {vmin} to {vmax} around a mean of {mean} (std {std}).",
    "Its centre is {mean}, its spread {std}, and its extremes {vmin} and {vmax}.",
    "Numerically: mean {mean}, deviation {std}, low {vmin}, high {vmax}.",
    "The series has mean {mean}, std {std}, and spans {vmin} to {vmax}.",   # heldout tail (2)
    "Summary: mean {mean}, standard deviation {std}, range [{vmin}, {vmax}].",
]
NOISE_SENT = [
    "The signal shows {noise_desc}.",
    "It carries {noise_desc}.",
    "This series exhibits {noise_desc}.",
    "The signal comes with {noise_desc}.",
    "Fluctuation-wise, it has {noise_desc}.",
    "Riding on top of the shape: {noise_desc}.",
    "Its disturbance level: {noise_desc}.",
    "As for noise, the series displays {noise_desc}.",
    "The fluctuation profile: {noise_desc}.",                 # heldout tail (2)
    "Its noise content amounts to {noise_desc}.",
]
PERIODIC_SENT = [
    "The signal is periodic with a period of about {p} {unit}.",
    "Yes -- it repeats roughly every {p} {unit}.",
    "It is periodic; the cycle length is approximately {p} {unit}.",
    "This series cycles with a period near {p} {unit}.",
    "A stable cycle of roughly {p} {unit} is present.",
    "It repeats itself about every {p} {unit}.",
    "Periodic: one full cycle spans close to {p} {unit}.",
    "The series shows clear repetition, about every {p} {unit}.",
    "A repeating cycle of about {p} {unit} is present.",     # heldout tail (2)
    "Periodic, with an approximate period of {p} {unit}.",
]
APERIODIC_SENT = [
    "The signal is not periodic.",
    "No repeating cycle is detected.",
    "It shows no periodic structure.",
    "This series does not repeat at any fixed interval.",
    "No stable cycle can be found here.",
    "The series is aperiodic.",
    "It lacks any consistent repetition.",
    "No periodicity is present in this signal.",
    "There is no consistent repetition in this signal.",     # heldout tail (2)
    "Aperiodic -- no stable cycle is present.",
]
AM_SENT = [
    "This is an amplitude-modulated wave: a fast carrier repeating about every {p_car} {unit}, shaped by a slow envelope with a period of roughly {p_mod} {unit} and a modulation depth of about {depth}.",
    "An AM signal -- carrier period around {p_car} {unit}, envelope period around {p_mod} {unit}, modulation depth near {depth}.",
    "The series is a fast oscillation (period ~{p_car} {unit}) whose amplitude swells and shrinks under an envelope repeating every ~{p_mod} {unit} (depth ~{depth}).",
    "Amplitude modulation is at work here: cycles of ~{p_car} {unit} inside an envelope of ~{p_mod} {unit}, depth about {depth}.",
    "A carrier repeating every ~{p_car} {unit} rides under a slow envelope of ~{p_mod} {unit} with modulation depth ~{depth}.",
    "This waveform is AM: fast component every ~{p_car} {unit}, slow envelope every ~{p_mod} {unit}, depth ~{depth}.",   # heldout tail (2)
    "Amplitude modulation: fast oscillation every ~{p_car} {unit}, slow envelope every ~{p_mod} {unit}, depth ~{depth}.",
]
DAMPED_SENT = [
    "This is a damped oscillation: it repeats about every {p} {unit} while its amplitude decays to roughly {endpct}% of the initial size by the end.",
    "A decaying oscillation -- period around {p} {unit}, with the swing shrinking to about {endpct}% of where it started.",
    "The series oscillates every ~{p} {unit} and dies down to ~{endpct}% of its initial amplitude.",
    "Damped oscillation at work: cycle length near {p} {unit}, amplitude fading to about {endpct}% by the end.",
    "It rings with a period of ~{p} {unit} while the envelope decays to ~{endpct}% of its starting size.",
    "An oscillation of period ~{p} {unit} whose swings fade to roughly {endpct}% of their initial size by the end.",   # heldout tail (2)
    "Damped oscillation: cycle length ~{p} {unit}, amplitude falling to ~{endpct}% by the end.",
]
GEN_PREFIX = [
    "Here is the generated series:", "Generated series:", "Here you go:",
    "The requested series is:", "Here is a series matching that description:",
    "Done -- the series follows:", "Producing it now:", "One matching series:",
    "As requested:",                                        # heldout tail (2)
    "The synthesized series follows:",
]
YFLIP_PREFIX = [        # band-preserving flip: no "negate"/"across zero" wording
    "Here is the flipped series:", "Flipped upside down:",
    "The vertical mirror, within the same range, is:",
    "Here is the series turned upside down:",
    "Peaks and troughs exchanged:", "Mirrored vertically:",
    "The vertically mirrored series is:",                   # heldout tail (2)
    "Upside-down version:",
]
TREV_PREFIX = [
    "Here is the time-reversed series:", "Reversed:", "Played backwards:",
    "The series in reverse order is:", "Running it backwards:",
    "Time flipped:",
    "Here it is, last point first:",                          # heldout tail (2)
    "Time-reversed version:",
]
NOISING_PREFIX = [
    "Here is the noisy series:", "The corrupted series is:", "With the noise added:",
    "Here is the series with that noise applied:", "After adding the noise:",
    "Noise applied:",
    "The contaminated series follows:",                       # heldout tail (2)
    "Noisy version:",
]
REPAIR_TEXT = [
    "This {noun} contains a few spike outliers. Remove the spikes but keep every "
    "other value exactly as observed, and output the repaired series.",
    "Repair this {noun}: replace only the spike points with plausible values and "
    "copy all remaining points unchanged.",
    "Some points in this {noun} are corrupted by spikes. Output the same series "
    "with just those spikes fixed -- do not alter any other point.",
    "Remove the outlier spikes from the following {noun} while preserving the "
    "rest of the values verbatim.",
    "Fix the spikes in this {noun}. Everything that is not a spike must be "
    "reproduced exactly as it appears.",
    "This {noun} was hit by a few spike artifacts. Return the series with the "
    "artifacts removed and all other readings untouched.",
    "Clean only the spikes out of this {noun}; leave the ordinary noise and all "
    "other values exactly as they are.",
    "Output this {noun} again with its spike outliers repaired and every "
    "non-spike value copied unchanged.",
    "Detect the spikes in this {noun} and output the series with those points "
    "corrected, keeping all others identical.",
    "Rewrite this {noun} so the spikes are gone but nothing else changes.",
    "Strip the spike artifacts from this {noun}; all other points must remain "
    "as observed.",                                           # heldout tail (2)
    "Return this {noun} with only its spike points repaired.",
]
REPAIR_TS = [
    "Remove the spikes from the {noun} above, keeping every other value exactly "
    "as observed, and output the repaired series.",
    "Repair it: fix only the spike points and copy all remaining points "
    "unchanged.",
    "Output the same series with just the spikes fixed -- do not alter any "
    "other point.",
    "Remove its outlier spikes while preserving the rest of the values "
    "verbatim.",
    "Fix the spikes; everything that is not a spike must be reproduced exactly.",
    "Return the series with the spike artifacts removed and all other readings "
    "untouched.",
    "Clean only the spikes out; leave the ordinary noise and all other values "
    "as they are.",
    "Output it again with the spike outliers repaired and every non-spike "
    "value copied unchanged.",
    "Detect the spikes and output the series with those points corrected, "
    "keeping all others identical.",                          # heldout tail (2)
    "Rewrite it so the spikes are gone but nothing else changes.",
]
SPANREP_TEXT = [
    "Consider positions {a} through {b} (1-based, inclusive) of this {noun}. "
    "Output that span with its spikes repaired and every non-spike value "
    "copied exactly as observed.",
    "From this {noun}, take the segment from position {a} to position {b} "
    "(1-based, inclusive), remove the spikes in it, and output only that "
    "repaired segment.",
    "Repair the spikes inside positions {a}-{b} (1-based, inclusive) of this "
    "{noun} and return just that stretch, all other points in it unchanged.",
    "Extract positions {a} to {b} (1-based, inclusive) from this {noun} and "
    "output them with the spike points fixed and the rest verbatim.",
    "Look at the window from position {a} to {b} (1-based, inclusive) in this "
    "{noun}. Output that window, spikes removed, every other value exact.",
    "Return the sub-series covering positions {a}-{b} (1-based, inclusive) of "
    "this {noun}, with its spikes corrected and nothing else altered.",
    "Only for positions {a} through {b} (1-based, inclusive): output the "
    "repaired values of this {noun}, keeping non-spike points identical.",
    "Cut out positions {a} to {b} (1-based, inclusive) of this {noun} and give "
    "that piece back with the spikes fixed.",                 # heldout tail (2)
    "Output positions {a}-{b} (1-based, inclusive) of this {noun} with spike "
    "points repaired and all other points copied unchanged.",
]
SPANREP_TS = [
    "Consider positions {a} through {b} (1-based, inclusive) of the {noun} "
    "above. Output that span with its spikes repaired and every non-spike "
    "value copied exactly as observed.",
    "Take its segment from position {a} to position {b} (1-based, inclusive), "
    "remove the spikes in it, and output only that repaired segment.",
    "Repair the spikes inside positions {a}-{b} (1-based, inclusive) and "
    "return just that stretch, all other points in it unchanged.",
    "Extract positions {a} to {b} (1-based, inclusive) and output them with "
    "the spike points fixed and the rest verbatim.",
    "For the window from position {a} to {b} (1-based, inclusive): output that "
    "window, spikes removed, every other value exact.",
    "Return the sub-series covering positions {a}-{b} (1-based, inclusive), "
    "with its spikes corrected and nothing else altered.",
    "Only for positions {a} through {b} (1-based, inclusive): output the "
    "repaired values, keeping non-spike points identical.",   # heldout tail (2)
    "Give back positions {a} to {b} (1-based, inclusive) with the spikes fixed "
    "and all other points copied unchanged.",
]
SPANREP_IDX_TEXT = [
    "Consider indices {a} through {b} (inclusive) of this {noun}. Output that "
    "span with its spikes repaired and every non-spike value copied exactly as "
    "observed.",
    "From this {noun}, take the segment from index {a} to index {b} "
    "(inclusive), remove the spikes in it, and output only that repaired "
    "segment.",
    "Repair the spikes inside indices {a}-{b} (inclusive) of this {noun} and "
    "return just that stretch, all other points in it unchanged.",
    "Extract indices {a} to {b} (inclusive) from this {noun} and output them "
    "with the spike points fixed and the rest verbatim.",
    "Look at the window from index {a} to {b} (inclusive) in this {noun}. "
    "Output that window, spikes removed, every other value exact.",
    "Only for indices {a} through {b} (inclusive): output the repaired values "
    "of this {noun}, keeping non-spike points identical.",
    "Cut out indices {a} to {b} (inclusive) of this {noun} and give that "
    "piece back with the spikes fixed.",                      # heldout tail (2)
    "Output indices {a}-{b} (inclusive) of this {noun} with spike points "
    "repaired and all other points copied unchanged.",
]
SPANREP_IDX_TS = [
    "Consider indices {a} through {b} (inclusive) of the {noun} above. Output "
    "that span with its spikes repaired and every non-spike value copied "
    "exactly as observed.",
    "Take its segment from index {a} to index {b} (inclusive), remove the "
    "spikes in it, and output only that repaired segment.",
    "Repair the spikes inside indices {a}-{b} (inclusive) and return just "
    "that stretch, all other points in it unchanged.",
    "Extract indices {a} to {b} (inclusive) and output them with the spike "
    "points fixed and the rest verbatim.",
    "For the window from index {a} to {b} (inclusive): output that window, "
    "spikes removed, every other value exact.",
    "Only for indices {a} through {b} (inclusive): output the repaired "
    "values, keeping non-spike points identical.",            # heldout tail (2)
    "Give back indices {a} to {b} (inclusive) with the spikes fixed and all "
    "other points copied unchanged.",
]
REPAIR_PREFIX = [
    "Here is the repaired series:", "With the spikes removed:",
    "Spikes fixed, everything else as observed:", "The repaired series is:",
    "After correcting the spike points:", "Spike artifacts removed:",
    "Here is the series with its spikes repaired:",           # heldout tail (2)
    "Repaired version:",
]
SPANREP_PREFIX = [
    "Here is the repaired segment:", "The requested span, spikes removed:",
    "That window with its spikes fixed:", "The repaired stretch is:",
    "Segment with spike points corrected:", "The requested positions, repaired:",
    "Here is that span with the spikes fixed:",               # heldout tail (2)
    "Repaired segment:",
]
DENOISING_PREFIX = [
    "Here is the clean series:", "The denoised series is:", "With the noise removed:",
    "The underlying clean signal is:", "After removing the noise:",
    "Noise stripped away:",
    "Here is the recovered clean series:",                    # heldout tail (2)
    "Clean version:",
]
MASKREC_PREFIX = [
    "Here is the reconstructed middle segment:", "The missing middle is:",
    "Filling the gap:", "The recovered segment is:", "Bridging the two pieces:",
    "The middle section, rebuilt:",
    "Here are the missing points:",                         # heldout tail (2)
    "The bridge between the two segments is:",
]
CTXFC_ANSWER = [
    "The observed pattern is {art_pattern}{noise_tail}. Continuing for {n} {unit}:",
    "This is {art_pattern} pattern{noise_tail}. The next {n} {unit} are:",
    "The series follows {art_pattern} shape{noise_tail}. Its continuation for {n} {unit}:",
    "I see {art_pattern} pattern{noise_tail}. Rolling it forward {n} {unit}:",
    "The shape is {art_pattern} one{noise_tail}. Extending by {n} {unit}:",
    "This series traces {art_pattern} curve{noise_tail}. The following {n} {unit}:",
    "Pattern: {art_pattern}{noise_tail}. Forecast of the next {n} {unit}:",   # heldout tail (2)
    "It traces {art_pattern} curve{noise_tail}. Extending by {n} {unit}:",
]

POOLS_INSTR = {
    ("caption_waveform", "text_first"): CAP_WAVE_TEXT,
    ("caption_waveform", "ts_first"): CAP_WAVE_TS,
    ("caption_stat", "text_first"): CAP_STAT_TEXT,
    ("caption_stat", "ts_first"): CAP_STAT_TS,
    ("caption_noise", "text_first"): CAP_NOISE_TEXT,
    ("caption_noise", "ts_first"): CAP_NOISE_TS,
    ("caption_full", "text_first"): CAP_FULL_TEXT,
    ("caption_full", "ts_first"): CAP_FULL_TS,
    ("caption_composite", "text_first"): CAP_FULL_TEXT,
    ("caption_composite", "ts_first"): CAP_FULL_TS,
    ("periodicity", "text_first"): PERIOD_TEXT,
    ("periodicity", "ts_first"): PERIOD_TS,
    ("gen_full", "text_first"): GEN_FULL,
    ("gen_waveform_only", "text_first"): GEN_WAVE,
    ("gen_constant", "text_first"): GEN_CONST,
    ("yflip", "text_first"): YFLIP_TEXT,
    ("yflip", "ts_first"): YFLIP_TS,
    ("treverse", "text_first"): TREV_TEXT,
    ("treverse", "ts_first"): TREV_TS,
    ("noising", "text_first"): NOISING_TEXT,
    ("noising", "ts_first"): NOISING_TS,
    ("denoising", "text_first"): DENOISING_TEXT,
    ("denoising", "ts_first"): DENOISING_TS,
    ("denoise_repair", "text_first"): REPAIR_TEXT,
    ("denoise_repair", "ts_first"): REPAIR_TS,
    ("denoise_span", "text_first"): SPANREP_TEXT,
    ("denoise_span", "ts_first"): SPANREP_TS,
    ("denoise_span_idx", "text_first"): SPANREP_IDX_TEXT,
    ("denoise_span_idx", "ts_first"): SPANREP_IDX_TS,
    ("context_forecasting", "text_first"): CTXFC_TEXT,
    ("context_forecasting", "ts_first"): CTXFC_TS,
    ("mask_recovery", "text_first"): MASKREC_TEXT,
    ("mask_recovery", "ts_first"): MASKREC_TS,
}


def _lex(rng, slots: dict) -> dict:
    s = dict(slots)
    s.setdefault("noun", str(rng.choice(NOUNS)))
    s.setdefault("unit", str(rng.choice(UNITS)))
    return s


def instruction(task: str, layout: str, slots: dict, rng,
                heldout: bool = False) -> str:
    if (task, layout) not in POOLS_INSTR:
        layout = "text_first"
    s = _lex(rng, slots)
    parts = []
    if task in OPENER_TASKS and rng.random() < OPENER_P:
        pool = OPEN_TS if layout == "ts_first" else OPEN_TEXT
        parts.append(_pick(pool, rng, heldout).format(**s))
    parts.append(_pick(POOLS_INSTR[(task, layout)], rng, heldout).format(**s))
    return assert_english(" ".join(parts))


def wave_sentence(pattern: str, rng, heldout: bool = False) -> str:
    return assert_english(_pick(WAVE_SENT, rng, heldout)
                          .format(art_pattern=art(pattern)))


def stat_sentence(mean, std, vmin, vmax, rng, heldout: bool = False) -> str:
    return assert_english(_pick(STAT_SENT, rng, heldout).format(
        mean=mean, std=std, vmin=vmin, vmax=vmax))


def noise_sentence(noise: str, rng, heldout: bool = False) -> str:
    return assert_english(_pick(NOISE_SENT, rng, heldout)
                          .format(noise_desc=NOISE_DESC[noise]))


def period_sentence(period_points, rng, heldout: bool = False) -> str:
    s = _lex(rng, {"p": period_points})
    pool = PERIODIC_SENT if period_points else APERIODIC_SENT
    return assert_english(_pick(pool, rng, heldout).format(**s))


def am_sentence(p_car: int, p_mod: int, depth: float, rng, heldout: bool = False) -> str:
    return assert_english(_pick(AM_SENT, rng, heldout).format(
        p_car=p_car, p_mod=p_mod, depth=depth, **_lex(rng, {})))


def damped_sentence(p: int, endpct: float, rng, heldout: bool = False) -> str:
    return assert_english(_pick(DAMPED_SENT, rng, heldout).format(
        p=p, endpct=endpct, **_lex(rng, {})))


def ctxfc_answer(pattern: str, noise: str, n: int, rng,
                 heldout: bool = False) -> str:
    tail = "" if noise == "clean" else f" with {NOISE_DESC[noise]}"
    s = _lex(rng, {"art_pattern": art(pattern), "noise_tail": tail, "n": n})
    return assert_english(_pick(CTXFC_ANSWER, rng, heldout).format(**s))


def gen_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(GEN_PREFIX, rng, heldout))


def yflip_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(YFLIP_PREFIX, rng, heldout))


def treverse_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(TREV_PREFIX, rng, heldout))


def noising_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(NOISING_PREFIX, rng, heldout))


def denoising_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(DENOISING_PREFIX, rng, heldout))


def repair_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(REPAIR_PREFIX, rng, heldout))


def spanrep_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(SPANREP_PREFIX, rng, heldout))


def maskrec_prefix(rng, heldout: bool = False) -> str:
    return assert_english(_pick(MASKREC_PREFIX, rng, heldout))
