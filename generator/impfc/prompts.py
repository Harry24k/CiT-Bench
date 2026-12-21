"""Context statistics and model instructions."""

from .config import SYSTEM


def word(table, f):
    for k, v in table.items():
        if abs(k - f) < 1e-9:
            return v
    raise KeyError(f)


def number(value):
    value = round(float(value), 2)
    return f"{value:.2f}".rstrip("0").rstrip(".") if value else "0"


def places(d):
    return f"{d} decimal place{'s' if d != 1 else ''}"


# Imputation
IMP_DEF = {
    "range": "The usual range is the usual signal's highest value minus its lowest within one cycle.",
    "interval": "The usual interval is the number of steps after which the usual signal repeats.",
    "centre": (
        "The upper and lower envelopes are the usual signal's highest and lowest values within one cycle, "
        "and the centre line is their midpoint; all three follow any gradual drift."
    ),
}
IMP_AMP_DEF = (
    IMP_DEF["centre"]
    + " The usual range is the distance between the upper and lower envelopes, so it excludes that drift."
)
RANGE_FRAC = {
    0.25: "a quarter of the usual range",
    0.5: "half the usual range",
    0.75: "three quarters of the usual range",
}
AMP_RANGE = {0.5: "half the usual range", 1.5: "one and a half times the usual range"}
PERIOD_RATIO = {
    0.5: "half the usual interval",
    1 / 3: "a third of the usual interval",
    0.25: "a quarter of the usual interval",
    2.0: "twice the usual interval",
}
LEVEL_FRAC = {
    0.5: "midway between the centre line and the upper envelope",
    0.25: "a quarter of the way from the centre line to the upper envelope",
    -0.25: "a quarter of the way from the centre line to the lower envelope",
    -0.5: "midway between the centre line and the lower envelope",
    1.0: "at the upper envelope",
    -1.0: "at the lower envelope",
}
# Forecasting
FC_ENVELOPES = (
    "The upper and lower envelopes are the usual signal's highest and lowest values within one cycle, "
    "and the centre line is their midpoint; all three follow any gradual drift."
)
FC_RANGE = "The usual range is the usual signal's highest value minus its lowest within one cycle, excluding gradual drift."
FC_INTERVAL = "The usual interval is the number of steps between successive repetitions of the usual pattern."
FC_RATIO = {
    0.25: "a quarter of its usual interval",
    1 / 3: "a third of its usual interval",
    0.5: "half its usual interval",
    2.0: "twice its usual interval",
}
DELAY_HEADER = (
    "Series Y is a delayed copy of series X: apart from noise, each value of Y repeats the value of X "
    "a fixed number of steps earlier, called the delay."
)


def fc_relative_position(sign, fraction, s):
    direction = sign * fraction
    envelope = "upper" if direction > 0 else "lower"
    amount = abs(fraction)
    if amount == 1:
        return f"at the {envelope} envelope as of step {s}"
    part = {0.25: "a quarter of the way", 0.5: "halfway", 0.75: "three quarters of the way"}[amount]
    return f"{part} from the centre line to the {envelope} envelope as of step {s}"


def series_text(index, values, d):
    cells = [f"{i}:NaN" if v is None else f"{i}:{v:.{d}f}" for i, v in zip(index, values)]
    return "\n".join(", ".join(cells[k : k + 16]) for k in range(0, len(cells), 16))


def answer_line(n, d, of_y):
    return f"Respond ONLY with the {n} values{' of series Y' if of_y else ''}, one per line in (index, value) format with {places(d)}. Do not explain."


def imp_prompt(row):
    inp, family = row["input"], row["requirement"]
    gs, ge = inp["gap"]
    n, d = ge - gs, inp["decimals"]
    y_text = series_text(range(len(inp["values"])), inp["values"], d)
    if family == "delay":
        ref = inp["reference"]
        x_text = series_text(range(ref["start"], ref["start"] + len(ref["values"])), ref["values"], d)
        series = (
            "Here are two time series in index:value format. Series X is complete; series Y has missing steps marked NaN:\n"
            f'<series name="X">\n{x_text}\n</series>\n<series name="Y">\n{y_text}\n</series>'
        )
        rules = (
            f"Steps {gs}-{ge - 1} of series Y ({n} values) are missing.\n"
            "Infer the usual delay and the noise strength from the observations.\n"
            "Outside the interval described in the context, the delay has its usual value.\n"
        )
    else:
        series = f"Here is the time series in index:value format, with the missing steps marked NaN:\n<series>\n{y_text}\n</series>"
        if family == "self_repetition":
            rules = (
                f"Steps {gs}-{ge - 1} ({n} values) are missing.\n"
                "Infer the quiet level, the bursts and the noise strength from the observations.\n"
                "The series stays at a quiet level apart from occasional short bursts; each burst leaves the quiet level and returns to it, with one or two peaks.\n"
                "Outside the interval described in the context, the missing steps stay at the quiet level.\n"
            )
        else:
            rules = (
                f"Steps {gs}-{ge - 1} ({n} values) are missing.\n"
                "Infer the usual signal and the noise strength from the observations.\n"
                "The usual signal is the repeating pattern without the change described in the context.\n"
                "Outside the interval described in the context, continue the usual signal and noise without restarting the pattern.\n"
            )
    user = (
        "I have a time series imputation task for you.\n\n"
        "Here is some context about what happens during the missing interval.\n"
        f"<context>\n{inp['context']}\n</context>\n\n{series}\n\n{rules}"
        "Noise is independent, zero-mean Gaussian with unchanged strength.\n"
        "Intervals include both endpoints.\n"
        "Return one plausible realization including noise, rather than a noise-free average.\n\n"
        + answer_line(n, d, family == "delay")
    )
    return [{"role": "system", "content": SYSTEM["imp"]}, {"role": "user", "content": user}]


def fc_prompt(row):
    inp, family = row["input"], row["requirement"]
    T, H, d, s = inp["forecast_start"], inp["horizon"], inp["decimals"], row["private"]["event"]["s"]
    y_text = series_text(range(T), inp["values"], d)
    if family == "delay":
        ref = inp["reference"]
        last = ref["start"] + len(ref["values"]) - 1
        x_text = series_text(range(ref["start"], last + 1), ref["values"], d)
        series = (
            f"Here are the observations of two series in index:value format. Series X is observed from step {ref['start']} "
            f"through step {last}; series Y is observed through step {T - 1}:\n"
            f'<series name="X">\n{x_text}\n</series>\n<series name="Y">\n{y_text}\n</series>'
        )
        rules = (
            f"Forecast series Y for steps {T}-{T + H - 1} ({H} values) using only the observations and context.\n"
            "Infer the usual delay and the noise strength from the observations.\n"
            f"Before step {s}, the delay has its usual value.\n"
        )
    else:
        series = f"Here are the past observations in index:value format:\n<series>\n{y_text}\n</series>"
        if family == "self_repetition":
            rules = (
                f"Forecast steps {T}-{T + H - 1} ({H} values) using only the past observations and context.\n"
                "Infer the quiet level, the bursts and the noise strength from the past observations.\n"
                "The series stays at a quiet level apart from occasional short bursts; each burst leaves the quiet level and returns to it, with one or two peaks.\n"
                f"Before step {s}, the series stays at its quiet level.\n"
            )
        else:
            rules = (
                f"Forecast steps {T}-{T + H - 1} ({H} values) using only the past observations and context.\n"
                "Infer the usual signal and noise strength from the past observations.\n"
                "The usual signal is the repeating pattern without the change described in the context, including any gradual drift.\n"
                f"Before step {s}, continue the usual signal and noise without restarting the pattern.\n"
            )
    user = (
        "I have a time series forecasting task for you.\n\n"
        "Here is some context about what will happen during the forecast interval.\n"
        f"<context>\n{inp['context']}\n</context>\n\n{series}\n\n{rules}"
        "Noise is independent, zero-mean Gaussian with unchanged strength.\n"
        "Intervals include both endpoints.\n"
        "Return one plausible realization including noise, rather than a noise-free average.\n\n"
        + answer_line(H, d, family == "delay")
    )
    return [{"role": "system", "content": SYSTEM["fc"]}, {"role": "user", "content": user}]
