#!/usr/bin/env python3
"""Verify release hashes, query alignment and scene assignments."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(task, name):
    with (ROOT / task / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_task(task):
    records = rows(task, "records.jsonl")
    ids = [r["id"] for r in records]
    if len(ids) != 400 or len(set(ids)) != 400:
        raise ValueError(f"{task}: expected 400 unique queries")
    for name in ("prompts.jsonl", "tags.jsonl"):
        if ids != [r["id"] for r in rows(task, name)]:
            raise ValueError(f"{task}: IDs in {name} do not match records.jsonl")

    cells = Counter((r["level"], r["axis"]) for r in records)
    expected = {(level, axis): 100 for level in (1, 2) for axis in ("magnitude", "temporal")}
    if cells != expected:
        raise ValueError(f"{task}: unexpected query allocation {cells}")

    scenes = {r["scene_id"] for r in records}
    counts = {"queries": len(ids), "scenes": len(scenes)}
    if task == "AD":
        pairs = rows(task, "pairs.jsonl")
        actual = [
            (r["scene_id"], r["level"], r["condition"], r["pair_id"], r["id"]) for r in records
        ]
        listed = [
            (p["scene_id"], p["level"], condition, p["pair_id"], query)
            for p in pairs
            for condition, query in zip(("A", "B"), p["ids"])
        ]
        if (
            len(scenes) != 100
            or len(pairs) != 200
            or len({p["pair_id"] for p in pairs}) != 200
            or any(len(p["ids"]) != 2 for p in pairs)
            or {(p["scene_id"], p["level"]) for p in pairs}
            != {(s, level) for s in scenes for level in (1, 2)}
        ):
            raise ValueError("AD: expected one A/B pair per scene and level")
        counts["pairs"] = len(pairs)
    else:
        index = rows(task, "scenes.jsonl")
        if len(scenes) != 200 or len(index) != 200 or {s["scene_id"] for s in index} != scenes:
            raise ValueError(f"{task}: expected 200 unique scenes")
        actual = [(r["scene_id"], r["level"], r["id"]) for r in records]
        listed = [(s["scene_id"], level, s[f"L{level}"]) for s in index for level in (1, 2)]
    if sorted(actual) != sorted(listed):
        raise ValueError(f"{task}: scene assignments do not match records.jsonl")
    return counts


def verify():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files_sha256"].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Package file missing or changed: {name}")
    return {
        "status": "PASS",
        "package": manifest["package"],
        "protocol_version": manifest["protocol_version"],
        "tasks": {task: verify_task(task) for task in ("AD", "IMP", "FC")},
        "verified_files": len(manifest["files_sha256"]),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
