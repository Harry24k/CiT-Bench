"""Prompt metadata shared by the three public evaluation sets."""


def request(query_id, task, version, messages):
    return {
        "id": query_id,
        "task": task,
        "dataset_version": version,
        "protocol_version": "cit-bench-2027-final-global-v2",
        "max_tokens": 2048,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": messages,
    }
