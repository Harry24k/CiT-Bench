"""The context declares the partner deviation normal. The current target stays fixed."""

AD_OUTPUT = (
    'Respond ONLY with the JSON object {"start": <int>, "end": <int>}. Do not explain. '
    "Output plain text only: no Markdown and no code fences."
)
AD_EXCLUSION_TASK = (
    "Report the one deviation that the context does not describe as normal.\n"
    "Use zero-based indices of the series (both endpoints included). Report the full interval affected by the deviation.\n\n"
    + AD_OUTPUT
)
TARGET_LINE = "Report only the deviation that matches this description: "
OTHERS_LINE = "Every other deviation is part of normal operation and must NOT be reported."
NORMAL_LINE = (
    "Deviations matching the following description are part of normal operation and must NOT be reported: "
)
REPORT_OTHER = "Report any other deviation from the usual signal as an anomaly."
BOUNDING_RULE = "For the matching clipping episode, return"
BOUNDING_RULE_EXCLUSION = "For the reported clipping episode, return"


def criterion(context):
    lines = context.split("\n")
    idx = [i for i, line in enumerate(lines) if line.startswith(TARGET_LINE)]
    assert len(idx) == 1 and lines[idx[0] + 1] == OTHERS_LINE, "unexpected context layout"
    return lines, idx[0], lines[idx[0]][len(TARGET_LINE) :]


def exclusion_context(own, partner):
    lines, i, _ = criterion(own)
    _, _, other = criterion(partner)
    new = lines[:i] + [NORMAL_LINE + other, REPORT_OTHER] + lines[i + 2 :]
    new = [line.replace(BOUNDING_RULE, BOUNDING_RULE_EXCLUSION) for line in new]
    return "\n".join(new)


def messages(row, partner):
    context = exclusion_context(row["context"], partner["context"])
    assert context.count(NORMAL_LINE) == 1 and TARGET_LINE not in context
    assert criterion(partner["context"])[2] in context
    assert criterion(row["context"])[2] not in context
    values = row["series"]
    series = "\n".join(
        ", ".join(f"{i}:{values[i]:.2f}" for i in range(s, min(s + 16, len(values))))
        for s in range(0, len(values), 16)
    )
    user = (
        "I have a time series anomaly detection task for you.\n\n<context>\n"
        + context
        + "\n</context>\n\nHere is the time series in index:value format:\n<series>\n"
        + series
        + "\n</series>\n\n"
        + AD_EXCLUSION_TASK
    )
    return [
        {"role": "system", "content": "You are a useful time series anomaly detection assistant."},
        {"role": "user", "content": user},
    ]
