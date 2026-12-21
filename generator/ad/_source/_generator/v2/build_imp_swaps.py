#!/usr/bin/env python3
"""Append IMP amplitude S variants without changing the frozen v2 E/R/N or AD.

The CLI rebuilds the complete current extension in --out. To extend an existing
base build in place, call append_swaps(out); it only writes IMP and its summary.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_v2 as B
from util import read_jsonl, sha, write_json, write_jsonl


def swapped_amplitude(relative):
    assert relative["role"] == "R" and relative["case"] == "amplitude"
    row = deepcopy(relative)
    p, inp = row["private"], row["input"]
    ev = p["target"]
    factor = 2.0 - ev["factor"]
    assert factor in B.IMP_AMP_FACTORS
    ev.update(factor=factor, range=factor * p["swing"])
    row.update(id=row["scene_id"] + "_S", role="S", gt_variant="B", reference_fraction=factor)
    row["tags"].update(information_mode="swapped", direction="reduced" if factor < 1 else "increased")
    row["instruction"]["factor"] = factor
    inp["context"] = B.imp_context("amplitude", ev, inp["decimals"], factor)
    p["fractions"]["B"] = factor
    usual, origin = np.asarray(p["usual_signal"]), np.asarray(p["scaling_origin"])
    mean = usual.copy()
    seg = slice(ev["s"], ev["s"] + ev["D"])
    mean[seg] = origin[seg] + factor * (usual[seg] - origin[seg])
    gs, ge = inp["gap"]
    p.update(full_mean=mean.tolist(), gt_mean=mean[gs:ge].tolist(),
             truth=(mean + np.asarray(p["noise"]))[gs:ge].tolist())
    return row


def append_swaps(out):
    out = Path(out)
    dest = out / "imp"
    # Re-applying is deterministic; old S rows are replaced, never duplicated.
    rows = [r for r in read_jsonl(dest / "subset.jsonl") if r["role"] != "S"]
    added = [swapped_amplitude(r) for r in rows if r["role"] == "R" and r["case"] == "amplitude"]
    files = {"subset.jsonl": added, "inputs.jsonl": [{"id": r["id"], **r["input"]} for r in added],
             "tags.jsonl": [{"id": r["id"], "scene_id": r["scene_id"], "role": "S", "tags": r["tags"]} for r in added]}
    old_prompts = {r["id"]: r for r in read_jsonl(dest / "prompts.jsonl")}
    prompts = []
    for r in added:
        pr = deepcopy(old_prompts[r["scene_id"] + "_R"])
        pr["id"] = r["id"]
        i = r["input"]
        pr["messages"] = B.text.imp_prompt_v4(i["context"], i["values"], i["gap"], i["decimals"])
        prompts.append(pr)
    files["prompts.jsonl"] = prompts
    added_ids = {r["id"] for r in added}
    for name, extra in files.items():
        original = [r for r in read_jsonl(dest / name) if r["id"] not in added_ids]
        write_jsonl(dest / name, original + extra)
    summary = B.summarize(rows + added, "imp")
    write_json(dest / "summary.json", {"version": B.IMP_VERSION, "seed": B.SEED, **summary})
    manifest = json.loads((dest / "manifest.json").read_text())
    manifest["artifact_sha256"] = {n: sha(dest / n) for n in manifest["artifact_sha256"]}
    manifest["code_sha256"]["v2/build_imp_swaps.py"] = sha(Path(__file__))
    write_json(dest / "manifest.json", manifest)
    top = json.loads((out / "summary.json").read_text())
    top["sets"]["imp"] = summary
    top["notes"][1] = ("IMP amplitude E/R/N/S (opposite 0.5/1.5 factor) and trend E/R; "
                       "AD amplitude and duration E/R/N/O; original E/R/N records unchanged")
    write_json(out / "summary.json", top)
    return summary


def build(out, scenes=B.SCENES):
    B.build(out, scenes)
    return append_swaps(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=B.OUT)
    ap.add_argument("--scenes", type=int, default=B.SCENES)
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.scenes), indent=1))
