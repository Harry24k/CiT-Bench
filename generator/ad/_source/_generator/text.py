"""Prompt text: usual-signal rules, reference listings, and the target / criterion sentences in the
explicit-value and reference-derived forms (design doc, sections 2-3 and 6)."""
from events import NOUN

RULES_IMP = ("The series follows a usual repeating pattern (the 'usual signal') plus independent, zero-mean Gaussian noise "
             "of one common strength. 'Centre line' means the midpoint between the usual signal's full-cycle lowest and "
             "highest values (its 'lower envelope' and 'upper envelope'); these follow any gradual drift of the pattern. "
             "Steps are counted from 0 and stated intervals include both endpoints. Apart from the events described here, "
             "the usual signal continued without resetting its pattern and the noise was unchanged. Infer the usual signal "
             "and the noise strength from the observations.")
FAMILY_RULE = {
    "trend": "In a temporary drift, an extra amount is added to the usual signal: it grows by a fixed amount each step (that amount at the first step, twice it at the second, and so on), then falls back to zero in equal decrements, reaching zero at the last fall step.",
    "frequency": "In such a segment the pattern repeats at a different interval; its centre line and amplitude are unchanged, and its phase accumulates continuously: it advances at the new rate inside the segment and at the usual rate afterwards, never resetting.",
    "point": "A single-step deviation changes the value at one step only; the usual signal and noise continue at every other step.",
    "range_excursion": "In an excursion the whole pattern is shifted beyond its usual range while keeping its shape and timing; the first and the last step of the excursion carry half of the shift.",
    "bounding": "In a capped segment the noisy reading is recorded as the cap whenever it lies beyond the cap (noise first, then capping, no further noise); readings not beyond the cap are unchanged.",
    "flat": "In a hold the usual signal is replaced by a constant level while the noise continues unchanged.",
}


def fmt(x, d):
    return f"{x:.{d}f}"


def rng_text(a, b):
    return f"steps {a} through {b}"


def from_to(a, b):
    return f"step {a} through step {b}"


def side_words(ev):
    if ev["family"] == "bounding":
        return ("cap", "above", "capped") if ev["side"] == "upper" else ("floor", "below", "floored")
    return None


def noun(ev, plural=False):
    n = NOUN[ev["family"]][1 if plural else 0]
    if ev["family"] == "bounding" and ev["side"] == "lower":
        n = n.replace("capped", "floored")
    return n


def locate(ref, locator):
    """How the context points at a reference event."""
    if locator == "span":
        return ("at " + rng_text(ref["s"], ref["s"] + ref["extent"] - 1)) if ref["family"] != "point" else f"at step {ref['s']}"
    if locator == "start":
        return f"beginning at step {ref['s']}"
    return f"beginning after the marker at step {ref['marker']}"


def reference_listing(refs, locator):
    plural = noun(refs[0], plural=True)
    if locator == "span":
        return f"Reference {plural} occurred {' and '.join(locate(r, 'span') for r in refs)}."
    if locator == "start":
        return f"Reference {plural} of the same kind began at step {refs[0]['s']} and at step {refs[1]['s']}."
    return (f"Reference {plural} of the same kind each began some steps after a marker; their markers were at steps "
            f"{refs[0]['marker']} and {refs[1]['marker']}.")


def param_clause(ev, d, ref=None, locator="span"):
    """The family parameter, as a number (ref None) or as 'the same as the reference ...'."""
    f = ev["family"]
    where = f"the reference {noun(ref)} {locate(ref, locator)}" if ref is not None else None
    if f == "trend":
        return (f"grew by {fmt(ev['rate'], d)} units each step" if ref is None
                else f"grew each step at the same rate as in {where}")
    if f == "frequency":
        return (f"the pattern repeated every {ev['period']} steps instead of its usual interval" if ref is None
                else f"the pattern repeated at the same interval as in {where}")
    if f == "point":
        dir_ = "above" if ev["sign"] > 0 else "below"
        return (f"the value was {fmt(ev['magnitude'], d)} units {dir_} the usual signal" if ref is None
                else f"the value deviated from the usual signal by the same amount and in the same direction as {where}")
    if f == "range_excursion":
        up = ev["sign"] > 0
        env = "its lower envelope lay" if up else "its upper envelope lay"
        rel = "above the usual upper envelope" if up else "below the usual lower envelope"
        shifted = "upward" if up else "downward"
        return (f"the whole pattern was shifted {shifted} so that {env} {fmt(ev['margin'], d)} units {rel}" if ref is None
                else f"the whole pattern was shifted {shifted} so that {env} {rel} by the same margin as in {where}")
    if f == "bounding":
        w, rel, _ = side_words(ev)
        if ev["bound"] < 0:                                   # a cap below (or a floor above) the centre line
            rel = "below" if rel == "above" else "above"
        return (f"readings beyond a {w} were recorded as the {w}; the {w} lay {fmt(abs(ev['bound']), d)} units {rel} the centre line" if ref is None
                else f"readings beyond a {w} were recorded as the {w}; the {w} lay at the same level as the {w} of {where}")
    if f == "flat":
        dir_ = "above" if ev["sign"] > 0 else "below"
        start = f"the value the usual signal had at step {ev['s']}" if ev.get("start_known", True) else "the value the usual signal had at the first step of the hold"
        return (f"the usual signal was replaced by a constant level {fmt(ev['level'], d)} units {dir_} {start}" if ref is None
                else f"the usual signal was replaced by a constant level that stood {dir_} {start} by the same amount as {where} stood {dir_} its own first-step value")
    raise ValueError(f)


def duration_clause(ev, ref=None, locator="start", form="past"):
    """'lasted N steps' / 'lasting N steps' / 'rose for N steps', or the reference form."""
    trend = ev["family"] == "trend"
    verb = {"past": "rose for" if trend else "lasted", "ing": "rising for" if trend else "lasting"}[form]
    if ref is None:
        return f"{verb} {ev['D']} steps"
    return f"{verb} as many steps as the reference {noun(ref)} {locate(ref, locator)} did"


def trend_fallback(ev, duration_hidden):
    if ev.get("recovery") == "halving":
        return f" then halved each step for {ev['m']} steps and was gone"
    return (" then fell back to zero in equal decrements over half as many steps as it rose, rounded up, reaching zero at the last of those steps"
            if duration_hidden else f" then fell back to zero in equal decrements over the following {ev['m']} steps, reaching zero at the last of them")


def imp_target_sentence(ev, group, mode, refs, d, locator):
    """mode: 'explicit' | ('reference', idx)."""
    f = ev["family"]
    ref = None if mode == "explicit" else refs[mode[1]]
    target = group.split("-")[0] in ("TR", "FR", "PT", "RG", "BD", "FL")   # the family parameter is the target
    pc = param_clause(ev, d, ref if target else None, locator)
    last = ev["s"] + extent_of(ev) - 1
    if group == "TM-POSITION":
        ev = dict(ev, start_known=False)
        pc = param_clause(ev, d, ref if target else None, locator)
        head = (f"Beginning {ev['delay']} steps after the marker at step {ev['marker']}" if ref is None
                else f"Beginning after the marker at step {ev['marker']} with the same delay as the reference {noun(ref)} {locate(ref, 'marker')}")
        if f == "point":
            return f"{head}, at that one step only, {pc}."
        if f == "trend":
            return f"{head}, an extra amount {pc} for {ev['D']} steps,{trend_fallback(ev, False)}."
        return f"{head} and {duration_clause(ev, form='ing')}, {pc}."
    if group == "TM-DURATION":
        dur = duration_clause(ev, ref, locator, form="ing")
        if f == "trend":
            return f"From step {ev['s']} an extra amount {pc}, {dur},{trend_fallback(ev, ref is not None)}."
        return f"Starting at step {ev['s']} and {dur}, {pc}."
    if f == "point":
        return f"At step {ev['s']} only, {pc}."
    if f == "trend":
        return f"From step {ev['s']} an extra amount {pc} for {ev['D']} steps,{trend_fallback(ev, False)}."
    return f"From {from_to(ev['s'], last)}, {pc}."


def extent_of(ev):
    from events import extent
    return extent(ev)


def imp_context(scene, variant, mode):
    """variant: which target parameter value ('A' or 'B'); mode: 'explicit' | ('reference', idx)."""
    ev = scene["targets"][variant]
    parts = [RULES_IMP, FAMILY_RULE[ev["family"]], reference_listing(scene["refs"], scene["locator"]),
             imp_target_sentence(ev, scene["group"], mode, scene["refs"], scene["decimals"], scene["locator"])]
    if scene["group"] == "TM-POSITION":
        parts.insert(3, "Markers are step indices given here; they carry no value of their own.")
    return " ".join(parts)


# ---------------------------------------------------------------- AD
RULES_AD = ("The following time series exhibits a recurring periodic pattern. The displayed values are standardized. "
            "Ordinary background noise is part of the normal pattern. 'Centre line' means the midpoint between the usual "
            "pattern's full-cycle lowest and highest values (its lower and upper envelopes); these follow any gradual drift. "
            "Intervals include both endpoints.")


def ad_reference_sentence(ref, locator):
    return f"A reference {noun(ref)} {locate(ref, locator)} is part of normal operation and must NOT be reported."


def ad_criterion(ev, group, mode, ref, locator):
    f = ev["family"]
    use_ref = mode == "reference"
    target = group.split("-")[0] in ("TR", "FR", "PT", "RG", "BD", "FL")
    ev = dict(ev, start_known=False)
    pc = param_clause(ev, 2, ref if (use_ref and target) else None, locator)
    if f == "trend":
        pc = "the extra amount " + pc
    if group == "TM-POSITION":
        head = (f"the {noun(ev)} that began {ev['delay']} steps after its marker" if not use_ref
                else f"the {noun(ev)} that began after its marker with the same delay as the reference {noun(ref)} {locate(ref, 'marker')}")
        return f"{head} (in it, {pc})"
    if group == "TM-DURATION":
        return f"the {noun(ev)} that {duration_clause(ev, ref if use_ref else None, 'start')} (in it, {pc})"
    return f"the {noun(ev)} in which {pc}"


def ad_context(scene, item):
    """item: 'E' (explicit, target), 'R' (reference, target), 'O' (explicit, other candidate)."""
    ev = scene["candidates"][0 if item in ("E", "R") else 1]
    ref = scene["reference"]
    parts = [RULES_AD, FAMILY_RULE[ev["family"]], ad_reference_sentence(ref, scene["locator"])]
    if scene["group"] == "TM-POSITION":
        parts.append("Each deviation began some steps after a marker; the markers are at steps "
                     + ", ".join(str(m) for m in scene["markers"]) + " (step indices only, no value of their own).")
    parts.append(f"Report only the deviation that matches this description: {ad_criterion(ev, scene['group'], 'reference' if item == 'R' else 'explicit', ref, scene['locator'])}. "
                 "Every other deviation is part of normal operation and must NOT be reported.")
    return "\n".join(parts)


# ---------------------------------------------------------------- reference = statistic of the usual pattern
RULES_IMP_STAT = (RULES_IMP + " 'Usual range' means the difference between the usual signal's full-cycle highest and lowest "
                  "values (upper envelope minus lower envelope); 'usual interval' means the number of steps after which the "
                  "usual pattern repeats.")
RANGE_FRAC = {.125: "one eighth of the usual range", .25: "a quarter of the usual range", .5: "half the usual range",
              .75: "three quarters of the usual range", 1.0: "the full usual range", 1.5: "one and a half times the usual range",
              2.0: "twice the usual range"}
INTERVAL_FRAC = {.25: "a quarter of a usual interval", .5: "half a usual interval", 1.0: "one usual interval",
                 1.5: "one and a half usual intervals", 2.0: "two usual intervals"}
PERIOD_RATIO = {2 / 9: "two ninths of the usual interval", .5: "half the usual interval", 1 / 3: "a third of the usual interval", .25: "a quarter of the usual interval", 2 / 3: "two thirds of the usual interval", 1.5: "one and a half times the usual interval",
                2.0: "twice the usual interval"}
LEVEL_FRAC = {.5: "midway between the centre line and the upper envelope", .25: "a quarter of the way from the centre line to the upper envelope",
              -.25: "a quarter of the way from the centre line to the lower envelope", -.5: "midway between the centre line and the lower envelope"}


def _frac(table, f):
    for k, v in table.items():
        if abs(k - f) < 1e-9:
            return v
    raise KeyError(f)


def stat_param_clause(ev, d, frac):
    """Family parameter as a number (frac None) or as a fraction of a statistic of the usual pattern."""
    f = ev["family"]
    if f == "trend":
        return (f"grew by {fmt(ev['rate'], d)} units each step" if frac is None
                else f"grew by the same amount each step, reaching {_frac(RANGE_FRAC, frac)} at the last step of its rise,")
    if f == "frequency":
        return (f"the pattern repeated every {ev['period']} steps instead of its usual interval" if frac is None
                else f"the pattern repeated at {_frac(PERIOD_RATIO, frac)}")
    if f == "point":
        dir_ = "above" if ev["sign"] > 0 else "below"
        return (f"the value was {fmt(ev['magnitude'], d)} units {dir_} the usual signal" if frac is None
                else f"the value was {_frac(RANGE_FRAC, frac)} {dir_} the usual signal")
    if f == "shift":
        shifted = "upward" if ev["sign"] > 0 else "downward"
        amount = f"{fmt(ev['amount'], d)} units" if frac is None else _frac(RANGE_FRAC, frac)
        return f"the whole pattern was shifted {shifted} by {amount}"
    if f == "range_excursion":
        up = ev["sign"] > 0
        env = "its lower envelope lay" if up else "its upper envelope lay"
        rel = "above the usual upper envelope" if up else "below the usual lower envelope"
        shifted = "upward" if up else "downward"
        amount = f"{fmt(ev['margin'], d)} units" if frac is None else _frac(RANGE_FRAC, frac)
        return f"the whole pattern was shifted {shifted} so that {env} {amount} {rel}"
    if f == "bounding":
        w, rel, _ = side_words(ev)
        if frac is None:
            if ev["bound"] < 0:
                rel = "below" if rel == "above" else "above"
            return f"readings beyond a {w} were recorded as the {w}; the {w} lay {fmt(abs(ev['bound']), d)} units {rel} the centre line"
        return f"readings beyond a {w} were recorded as the {w}; the {w} lay {_frac(LEVEL_FRAC, frac if ev['side'] == 'upper' else -frac)}"
    if f == "flat":
        dir_ = "above" if ev["sign"] > 0 else "below"
        start = f"the value the usual signal had at step {ev['s']}" if ev.get("start_known", True) else "the value the usual signal had at the first step of the hold"
        amount = f"{fmt(ev['level'], d)} units" if frac is None else _frac(RANGE_FRAC, frac)
        return f"the usual signal was replaced by a constant level {amount} {dir_} {start}"
    raise ValueError(f)


def stat_duration(ev, frac, form="ing"):
    trend = ev["family"] == "trend"
    verb = {"past": "rose for" if trend else "lasted", "ing": "rising for" if trend else "lasting"}[form]
    return f"{verb} {ev['D']} steps" if frac is None else f"{verb} {_frac(INTERVAL_FRAC, frac)}"


def imp_target_sentence_stat(ev, group, mode, d):
    """mode: 'explicit' | ('statistic', fraction). The fraction applies to the group's target parameter."""
    f = ev["family"]
    frac = None if mode == "explicit" else mode[1]
    is_family_param = group.split("-")[0] in ("TR", "FR", "PT", "RG", "BD", "FL")
    if group == "TM-POSITION":
        ev = dict(ev, start_known=False)
        pc = stat_param_clause(ev, d, None)
        delay = f"{ev['delay']} steps" if frac is None else _frac(INTERVAL_FRAC, frac)
        head = f"Beginning {delay} after the marker at step {ev['marker']}"
        if f == "point":
            return f"{head}, at that one step only, {pc}."
        if f == "trend":
            return f"{head}, an extra amount {pc} for {ev['D']} steps,{trend_fallback(ev, False)}."
        return f"{head} and {stat_duration(ev, None)}, {pc}."
    if group == "TM-DURATION":
        pc = stat_param_clause(ev, d, None)
        dur = stat_duration(ev, frac)
        if f == "trend":
            return f"From step {ev['s']} an extra amount {pc}, {dur},{trend_fallback(ev, frac is not None)}."
        return f"Starting at step {ev['s']} and {dur}, {pc}."
    pc = stat_param_clause(ev, d, frac if is_family_param else None)
    last = ev["s"] + extent_of(ev) - 1
    if f == "point":
        return f"At step {ev['s']} only, {pc}."
    if f == "trend":
        if frac is not None:      # "grew by the same amount each step for D steps, reaching <fraction> at the last step of its rise, then ..."
            head, tail = pc.split(", reaching ")
            return f"From step {ev['s']} an extra amount {head} for {ev['D']} steps, reaching {tail}{trend_fallback(ev, False)}."
        return f"From step {ev['s']} an extra amount {pc} for {ev['D']} steps,{trend_fallback(ev, False)}."
    return f"From {from_to(ev['s'], last)}, {pc}."


def imp_context_stat(scene, variant, mode):
    ev = scene["targets"][variant]
    parts = [RULES_IMP_STAT, FAMILY_RULE[ev["family"]], imp_target_sentence_stat(ev, scene["group"], mode, scene["decimals"])]
    if scene["group"] == "TM-POSITION":
        parts.insert(2, "Markers are step indices given here; they carry no value of their own.")
    return " ".join(parts)


# ---------------------------------------------------------------- v4-style prompt: <context> holds the event only, rules are common
COMMON_RULES = (
    "Steps {gs}-{ge} ({W} values) are missing.\n"
    "Infer the usual signal and the noise strength from the observations.\n"
    "The usual signal is the repeating pattern without the event; noise is independent,\n"
    "zero-mean Gaussian with unchanged strength.\n"
    "Intervals include both endpoints. Outside the event, continue the usual signal and\n"
    "noise without restarting the pattern.\n"
    "Return one plausible realization including noise, rather than a noise-free average.")
# definitions used by a family's context; they go into <context> of both E and R, never into the common block
DEFINITION = {
    "range": "The usual range is the usual signal's highest value minus its lowest within one cycle.",
    "interval": "The usual interval is the number of steps after which the usual signal repeats.",
    "envelope": "The upper and lower envelopes are the usual signal's highest and lowest values within one cycle; they follow any gradual drift.",
    "centre": "The centre line is the midpoint between the usual signal's lowest and highest values within one cycle; the upper and lower envelopes are those values; they follow any gradual drift.",
}
FAMILY_DEFS = {"shift": ("range",), "trend": ("range",), "point": ("range",), "flat": ("range",), "frequency": ("interval",),
               "range_excursion": ("range", "envelope"), "bounding": ("centre",)}
# one short clause per family where the target sentence alone would leave the answer undefined
EVENT_CLAUSE = {
    "shift": " Its shape and timing were unchanged.", "trend": "", "point": "",
    "frequency": " Its amplitude and level were unchanged; the phase kept accumulating at the new rate inside the segment and at the usual rate afterwards, without resetting.",
    "range_excursion": " The first and the last step of the shift carried half of it; the pattern's shape and timing were unchanged.",
    "bounding": " Capping applied to the noisy reading, with no further noise; other readings were unchanged.",
    "flat": " Noise continued as usual.",
}


def imp_context_body(scene, variant, mode):
    """Text inside <context>: target sentence, the family's clause, then the definitions this family's
    sentences use (identical in E and R; TM groups add the interval definition and the marker note)."""
    ev = scene["targets"][variant]
    fam = ev["family"]
    body = imp_target_sentence_stat(ev, scene["group"], mode, scene["decimals"]) + EVENT_CLAUSE[fam].replace("Capping", "Bounding" if ev.get("side") == "lower" else "Capping")
    defs = []
    if scene["group"] in ("TM-DURATION", "TM-POSITION"):
        defs.append("interval")
        if fam in ("range_excursion", "bounding"):        # the explicit family parameter still names envelopes / the centre line
            defs += [d for d in FAMILY_DEFS[fam] if d != "range"]
    else:
        defs += list(FAMILY_DEFS[fam])
    body += "".join(" " + DEFINITION[d] for d in defs)
    if scene["group"] == "TM-POSITION":
        body += " The marker is a step index only."
    return body


def imp_prompt_v4(context, values, gap, d):
    gs, ge = gap
    W = ge - gs
    rows = [", ".join(f"{i}:NaN" if values[i] is None else f"{i}:{values[i]:.{d}f}" for i in range(s, min(s + 16, len(values)))) for s in range(0, len(values), 16)]
    user = ("I have a time series imputation task for you.\n\n"
            "Here is some context about what happens during the missing interval.\n<context>\n" + context + "\n</context>\n\n"
            "Here is the time series in index:value format, with the missing steps marked NaN:\n<series>\n" + "\n".join(rows) + "\n</series>\n\n"
            + COMMON_RULES.format(gs=gs, ge=ge - 1, W=W) + "\n\n"
            f"Return all {W} values between <answer> and </answer> tags, one per line in\n(index, value) format, with {d} decimal place{'s' if d != 1 else ''} in the original units.\n"
            "Do not include any other information inside the tags.\n\nExample:\n<answer>\n"
            f"({gs}, {0:.{d}f})\n({gs + 1}, {0:.{d}f})\n</answer>")
    return [{"role": "system", "content": "You are a useful time series imputation assistant."}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- IMP v1 (2026-09-22): four families, RoI always explicit
LEVEL_FRAC.update({1.0: "at the upper envelope", -1.0: "at the lower envelope"})
IMP_DEFINITION = {
    "range": "The usual range is the usual signal's highest value minus its lowest within one cycle.",
    "interval": "The usual interval is the number of steps after which the usual signal repeats.",
    "centre": "The upper and lower envelopes are the usual signal's highest and lowest values within one cycle, and the centre line is their midpoint; all three follow any gradual drift.",
}
IMP_FAMILY_DEF = {"shift": "range", "trend": "range", "frequency": "interval", "flat": "centre", "bounding": "centre"}
IMP_NONE = "Nothing unusual happened in the missing part."


def imp_event_sentence(ev, d, frac=None):
    """What happened and where (the interval in steps), then the parameter as a number (frac None) or as a
    fraction of the family's statistic of the usual pattern. E and R differ in that parameter phrase only."""
    f, s = ev["family"], ev["s"]
    if f == "trend":
        D, m = ev["D"], ev["m"]
        up = ev["sign"] > 0
        head = "the signal drifted above its usual pattern" if up else "the signal drifted below its usual pattern"
        what = "excess" if up else "shortfall"
        growth = (f"grew by {fmt(ev['rate'], d)} units each step for {D} steps" if frac is None
                  else f"grew by the same amount each step for {D} steps, reaching {_frac(RANGE_FRAC, frac)} at step {s + D - 1}")
        if ev.get("recovery") == "halving":
            tail = f"then halved each step for {m} steps and was gone from step {s + D + m} on"
        else:
            tail = f"then fell back in equal steps, reaching zero at step {s + D + m - 1}"
        return f"Starting at step {s}, {head}: the {what} {growth}, {tail}."
    last = s + ev["D"] - 1
    if f == "shift":
        shifted = "upward" if ev["sign"] > 0 else "downward"
        amount = f"{fmt(ev['amount'], d)} units" if frac is None else _frac(RANGE_FRAC, frac)
        return f"From step {s} through step {last}, the whole pattern was shifted {shifted} by {amount}; its shape and timing were unchanged."
    if f == "frequency":
        new = f"every {ev['period']} steps instead of at its usual interval" if frac is None else f"at {_frac(PERIOD_RATIO, frac)}"
        return (f"From step {s} through step {last}, the pattern repeated {new}; its shape, amplitude and level were unchanged, "
                "and it was not reset at either end.")
    if f == "flat":
        level = (f"{fmt(ev['level'], d)} units {'above' if ev['sign'] > 0 else 'below'} the centre line" if frac is None
                 else _frac(LEVEL_FRAC, ev["sign"] * frac))
        return (f"From step {s} through step {last}, the signal was held at a constant level instead of following its usual pattern; "
                f"noise continued as usual. The level was {level} as of step {s}.")
    if f == "bounding":
        upper = ev["side"] == "upper"
        w, beyond, within = ("cap", "above", "below") if upper else ("floor", "below", "above")
        if frac is None:
            rel = ("above" if ev["bound"] > 0 else "below") if upper else ("below" if ev["bound"] > 0 else "above")
            level = f"{fmt(abs(ev['bound']), d)} units {rel} the centre line"
        else:
            level = _frac(LEVEL_FRAC, frac if upper else -frac)
        return (f"From step {s} through step {last}, a {w} was in effect: readings {beyond} it were recorded as exactly the {w}, "
                f"and readings {within} it were unaffected. The {w} was {level}.")
    raise ValueError(f)


AD_CLAUSE = {"shift": " Its shape and timing were unchanged.",
             "frequency": " Its shape, amplitude and level were unchanged, and it was not reset at either end.",
             "flat": " Noise continued as usual.", "bounding": ""}


def ad_criterion_v1(ev, d, frac=None):
    """The description of one deviation for AD (no interval: the model must find it), same vocabulary as the IMP v1 sentences."""
    f = ev["family"]
    if f == "shift":
        shifted = "upward" if ev["sign"] > 0 else "downward"
        amount = f"{fmt(ev['amount'], d)} units" if frac is None else _frac(RANGE_FRAC, frac)
        return f"a level shift in which the whole pattern was shifted {shifted} by {amount}"
    if f == "frequency":
        new = f"every {ev['period']} steps instead of at its usual interval" if frac is None else f"at {_frac(PERIOD_RATIO, frac)}"
        return f"a segment in which the pattern repeated {new}"
    if f == "flat":
        level = (f"{fmt(ev['level'], d)} units {'above' if ev['sign'] > 0 else 'below'} the centre line" if frac is None
                 else _frac(LEVEL_FRAC, ev["sign"] * frac))
        return f"a hold in which the signal stayed at a constant level instead of following its usual pattern; the level was {level} as of the hold's first step"
    if f == "bounding":
        upper = ev["side"] == "upper"
        w, beyond, within = ("cap", "above", "below") if upper else ("floor", "below", "above")
        if frac is None:
            rel = ("above" if ev["bound"] > 0 else "below") if upper else ("below" if ev["bound"] > 0 else "above")
            level = f"{fmt(abs(ev['bound']), d)} units {rel} the centre line"
        else:
            level = _frac(LEVEL_FRAC, frac if upper else -frac)
        return (f"a {w}ped segment in which readings {beyond} the {w} were recorded as exactly the {w}, and readings {within} it were unaffected; "
                f"the {w} was {level}").replace("floorped", "floored")
    raise ValueError(f)


def imp_context_v1(ev, d, frac=None):
    """Text inside <context>: the event sentence(s) plus the one definition the family uses (same in E and R)."""
    return imp_event_sentence(ev, d, frac) + " " + IMP_DEFINITION[IMP_FAMILY_DEF[ev["family"]]]
