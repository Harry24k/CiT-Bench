"""Only the direct prompt is exposed by this benchmark."""
from common import PROTOCOL, VERSION

# The answer-only line used through v7, restored in v15.
DIRECT = "Do not include any other information (e.g., comments or reasoning) in your response: output the <answer> block only."
# The v8-v14 sentences; rendered only to verify the frozen history.
DIRECT_V8_V14 = (
    "You must provide your answer ONLY in a single <answer>...</answer> block, using the format specified above.\n"
    "Do not include any other information, such as explanations, reasoning, comments, or Markdown code fences."
)


def ad_task(direct=DIRECT):
    return ("Report the one deviation that matches the description in the context.\n"
            "Exactly one segment matches the requested property. A segment with a clearly different property does not match.\n"
            "Return its full interval as a JSON object between <answer> and </answer> tags, in the form\n"
            '{"start": <int>, "end": <int>} using zero-based indices of the series (both endpoints included).\n'
            + direct + '\n\nExample:\n<answer>{"start": 120, "end": 145}</answer>')


AD_TASK = ad_task()


def messages_for(row, direct=DIRECT):
    if row["task"] == "ad":
        values = row["series"]
        series = "\n".join(", ".join(f"{i}:{values[i]:.2f}" for i in range(s, min(s + 16, len(values))))
                           for s in range(0, len(values), 16))
        user = ("I have a time series anomaly detection task for you.\n\n<context>\n" + row["context"]
                + "\n</context>\n\nHere is the time series in index:value format:\n<series>\n"
                + series + "\n</series>\n\n" + ad_task(direct))
        return [{"role": "system", "content": "You are a useful time series anomaly detection assistant."},
                {"role": "user", "content": user}]
    # Keep the established IMP layout, including plausible-realization and noise instructions.
    from generation import text
    inp = row["input"]
    messages = text.imp_prompt_v4(inp["context"], inp["values"], inp["gap"], inp["decimals"])
    old = "Do not include any other information inside the tags.\n\nExample:"
    assert messages[1]["content"].count(old) == 1
    messages[1]["content"] = messages[1]["content"].replace(old, direct + "\n\nExample:")
    return messages


def request_for(row, direct=DIRECT):
    p = PROTOCOL
    return {"id": row["id"], "track": row["task"].upper(), "mode": "tagged", "prompt_style": "direct",
            "dataset_version": VERSION, "n": p[row["task"]]["rounds"][0],
            **{k: p[k] for k in ("max_tokens", "temperature", "top_p", "top_k", "chat_template_kwargs")},
            "messages": messages_for(row, direct)}
