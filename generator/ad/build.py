#!/usr/bin/env python3
"""Regenerate all four released AD files from the original seeded generators.

No released data, model outputs, GPU, or external workspace is needed. The
optional --check-against directory is read only after generation finishes.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "_source"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "global_draft"))

from common import PROTOCOL, QUOTAS, VERSION, write_jsonl  # noqa: E402
from generation import expand, scene_rows  # noqa: E402
from prompts import DIRECT, ad_task, request_for  # noqa: E402
from build_global_prompts import (  # noqa: E402
    AD_EXCLUSION_TASK, NORMAL_LINE, OTHERS_LINE, TARGET_LINE,
    criterion, exclusion_context, split_context,
)

PROTOCOL_VERSION = "cit-bench-2027-final-global-v2"
FILES = ("records.jsonl", "prompts.jsonl", "tags.jsonl", "pairs.jsonl")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def released_prompt(row, partner):
    """Apply the evaluated normal-exclusion framing and answer-only format.

    This is the AD/global branch of runs/format_search/run_format.py, with
    the metadata layout used by packaging/build_final_t3.py.
    """
    original = request_for(row)
    system, user = [m["content"] for m in original["messages"]]
    task = ad_task(DIRECT)
    assert user.endswith(task), row["id"]
    head, context, tail = split_context(user[:-len(task)])
    assert context == row["context"]
    user = (head + "<context>\n" + exclusion_context(context, partner["context"])
            + "\n</context>" + tail + AD_EXCLUSION_TASK)
    assert user.count(NORMAL_LINE) == 1
    assert TARGET_LINE not in user and OTHERS_LINE not in user
    assert criterion(partner["context"])[2] in user
    assert criterion(context)[2] not in user
    assert "<answer>" not in user
    return {
        "id": row["id"], "task": "ad", "dataset_version": VERSION,
        "protocol_version": PROTOCOL_VERSION,
        **{k: PROTOCOL[k] for k in (
            "max_tokens", "temperature", "top_p", "top_k", "chat_template_kwargs")},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }


def build(out, check_against=None):
    out = Path(out).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {out}")
    rows = []
    for family, count in QUOTAS["ad"].items():
        for j in range(count):
            rows.extend(expand("ad", family, j, scene_rows("ad", family, j)))
        print(f"AD {family}: {count} scenes generated", flush=True)
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) == 400
    assert len({r["scene_id"] for r in rows}) == 100
    cells = Counter(f"L{r['level']}/{r['axis']}" for r in rows)
    assert len(cells) == 4 and all(n == 100 for n in cells.values())
    tags, pairs, prompts = [], [], []
    meta_keys = ("id", "scene_id", "pair_id", "task", "axis", "requirement",
                 "level", "condition", "target_attribute")
    for row in rows:
        partner_id = row["id"][:-1] + ("B" if row["condition"] == "A" else "A")
        partner = by_id[partner_id]
        assert row["series"] == partner["series"]
        assert row["answer"] != partner["answer"]
        assert not row["is_null"]
        tags.append({**{k: row[k] for k in meta_keys}, "tags": row["tags"]})
        if row["condition"] == "A":
            pairs.append({
                "pair_id": row["pair_id"], "scene_id": row["scene_id"], "task": "ad",
                "axis": row["axis"], "requirement": row["requirement"],
                "level": row["level"], "ids": [row["id"], partner_id],
            })
        prompts.append(released_prompt(row, partner))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in zip(FILES, (rows, prompts, tags, pairs)):
        write_jsonl(out / name, data)
    hashes = {name: sha(out / name) for name in FILES}
    report = {"status": "PASS", "scenes": 100, "queries": 400, "pairs": 200,
              "queries_by_cell": dict(cells), "sha256": hashes}
    if check_against is not None:
        reference = Path(check_against).resolve()
        equal = {name: (reference / name).is_file()
                 and hashes[name] == sha(reference / name) for name in FILES}
        report["byte_identical_to_release"] = equal
        if not all(equal.values()):
            raise ValueError(f"Regenerated files differ from reference: {equal}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    ap.add_argument("--check-against", type=Path,
                    help="Compare all four generated files byte for byte with this AD directory")
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.check_against), indent=2))
