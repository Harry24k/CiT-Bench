#!/usr/bin/env python3
"""Global (answer-only, no tags) prompt drafts built from the saved v15 requests. Reads evalsets/, writes only here.

AD target    : v15 context unchanged; the task block after </series> becomes the multiseed v9 global instruction.
AD exclusion : the partner (same scene, same Level, other condition) criterion is stated as normal, as in AD v8/v9;
               the answer is the row's own candidate, so the ground truth does not change.
IMP          : v15 context and rules unchanged; the answer block and example become the IMP v4 global instruction.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import VERSION, read_jsonl, write_jsonl  # noqa: E402
from prompts import DIRECT, ad_task  # noqa: E402

AD_OUTPUT = ('Respond ONLY with the JSON object {"start": <int>, "end": <int>}. Do not explain. '
             'Output plain text only: no Markdown and no code fences.')
AD_TARGET_TASK = ("Report the one deviation that matches the description in the context.\n"
                  "Exactly one segment matches the requested property. A segment with a clearly different property does not match.\n"
                  "Return its full interval using zero-based indices of the series (both endpoints included).\n\n" + AD_OUTPUT)
AD_EXCLUSION_TASK = ("Report the one deviation that the context does not describe as normal.\n"
                     "Use zero-based indices of the series (both endpoints included). Report the full interval affected by the deviation.\n\n"
                     + AD_OUTPUT)
TARGET_LINE = "Report only the deviation that matches this description: "
OTHERS_LINE = "Every other deviation is part of normal operation and must NOT be reported."
NORMAL_LINE = "Deviations matching the following description are part of normal operation and must NOT be reported: "
REPORT_OTHER = "Report any other deviation from the usual signal as an anomaly."
BOUNDING_RULE = "For the matching clipping episode, return"
BOUNDING_RULE_EXCLUSION = "For the reported clipping episode, return"


def split_context(user):
    head, sep, rest = user.partition("<context>\n")
    context, sep2, tail = rest.partition("\n</context>")
    assert sep and sep2
    return head, context, tail


def criterion(context):
    lines = context.split("\n")
    idx = [i for i, line in enumerate(lines) if line.startswith(TARGET_LINE)]
    assert len(idx) == 1 and lines[idx[0] + 1] == OTHERS_LINE, "unexpected context layout"
    return lines, idx[0], lines[idx[0]][len(TARGET_LINE):]


def exclusion_context(own, partner):
    lines, i, _ = criterion(own)
    _, _, other = criterion(partner)
    new = lines[:i] + [NORMAL_LINE + other, REPORT_OTHER] + lines[i + 2:]
    new = [line.replace(BOUNDING_RULE, BOUNDING_RULE_EXCLUSION) for line in new]
    return "\n".join(new)


def request(base, messages, variant, max_tokens=2048):
    return {"id": base["id"], "track": base["track"], "variant": variant, "prompt_style": "global",
            "dataset_version": VERSION, "n": base["n"], "max_tokens": max_tokens,
            **{k: base[k] for k in ("temperature", "top_p", "top_k", "chat_template_kwargs")}, "messages": messages}


def build_ad():
    records = {r["id"]: r for r in read_jsonl(ROOT / "evalsets/ad/records.jsonl")}
    saved = read_jsonl(ROOT / "evalsets/ad/prompts.jsonl")
    target, exclusion = [], []
    by_id = {p["id"]: p for p in saved}
    for p in saved:
        system, user = [m["content"] for m in p["messages"]]
        assert user.endswith(ad_task(DIRECT)), p["id"]
        body = user[: -len(ad_task(DIRECT))]
        target.append(request(p, [{"role": "system", "content": system},
                                  {"role": "user", "content": body + AD_TARGET_TASK}], "global_target"))
        partner_id = p["id"][:-1] + ("B" if p["id"].endswith("A") else "A")
        partner = records[partner_id]["context"]
        own = records[p["id"]]["context"]
        head, context, tail = split_context(body)
        assert context == own
        new_body = head + "<context>\n" + exclusion_context(own, partner) + "\n</context>" + tail
        exclusion.append(request(p, [{"role": "system", "content": system},
                                     {"role": "user", "content": new_body + AD_EXCLUSION_TASK}], "global_exclusion"))
    return target, exclusion, records, by_id


def build_imp():
    records = {r["id"]: r for r in read_jsonl(ROOT / "evalsets/imp/records.jsonl")}
    out = []
    for p in read_jsonl(ROOT / "evalsets/imp/prompts.jsonl"):
        r = records[p["id"]]
        gs, ge = r["input"]["gap"]
        d, W = r["input"]["decimals"], ge - gs
        system, user = [m["content"] for m in p["messages"]]
        old = (f"Return all {W} values between <answer> and </answer> tags, one per line in\n(index, value) format, "
               f"with {d} decimal place{'s' if d != 1 else ''} in the original units.\n" + DIRECT +
               f"\n\nExample:\n<answer>\n({gs}, {0:.{d}f})\n({gs + 1}, {0:.{d}f})\n</answer>")
        assert user.endswith(old), p["id"]
        new = (f"Respond ONLY with the {W} values, one per line in (index, value) format "
               f"with {d} decimal place{'s' if d != 1 else ''}. Do not explain.")
        out.append(request(p, [{"role": "system", "content": system},
                               {"role": "user", "content": user[: -len(old)] + new}], "global"))
    return out


def check(target, exclusion, imp, ad_records):
    series = lambda u: re.search(r"<series>\n.*?\n</series>", u, re.S).group(0)
    saved_ad = {p["id"]: p for p in read_jsonl(ROOT / "evalsets/ad/prompts.jsonl")}
    saved_imp = {p["id"]: p for p in read_jsonl(ROOT / "evalsets/imp/prompts.jsonl")}
    for t, x in zip(target, exclusion):
        base = saved_ad[t["id"]]["messages"][1]["content"]
        tu, xu = t["messages"][1]["content"], x["messages"][1]["content"]
        assert series(tu) == series(xu) == series(base)
        assert split_context(tu)[1] == ad_records[t["id"]]["context"]
        assert "<answer>" not in tu and "<answer>" not in xu
        assert xu.count(NORMAL_LINE) == 1 and TARGET_LINE not in xu and OTHERS_LINE not in xu
        partner = ad_records[t["id"][:-1] + ("B" if t["id"].endswith("A") else "A")]["context"]
        assert criterion(partner)[2] in xu and criterion(ad_records[t["id"]]["context"])[2] not in xu
    for q in imp:
        u = q["messages"][1]["content"]
        assert series(u) == series(saved_imp[q["id"]]["messages"][1]["content"]) and "<answer>" not in u
    return {"ad_target": len(target), "ad_exclusion": len(exclusion), "imp": len(imp),
            "series_unchanged": True, "no_answer_tags": True,
            "exclusion_uses_partner_criterion_only": True}


def main():
    target, exclusion, ad_records, _ = build_ad()
    imp = build_imp()
    summary = check(target, exclusion, imp, ad_records)
    write_jsonl(HERE / "ad/prompts_global_target.jsonl", target)
    write_jsonl(HERE / "ad/prompts_global_exclusion.jsonl", exclusion)
    write_jsonl(HERE / "imp/prompts_global.jsonl", imp)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
