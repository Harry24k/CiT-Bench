"""Generate the released JSONL files into a new directory."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .ad import build as ad
from .impfc import build as impfc


def generate(task, out, reference):
    tables = ad.build() if task == "ad" else impfc.build(task)
    records = tables["records"]
    cells = Counter((r["level"], r["axis"]) for r in records)
    expected = {(lv, axis): 100 for lv in (1, 2) for axis in ("magnitude", "temporal")}
    if cells != expected or len({r["id"] for r in records}) != 400:
        raise ValueError(f"Invalid query allocation for {task}: {cells}")
    dest = out / task.upper()
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = dest / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
        if reference:
            original = reference / task.upper() / path.name
            if path.read_bytes() != original.read_bytes():
                raise ValueError(f"{path} differs from {original}")
            print(f"Verified {original}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output root for AD/, IMP/ and FC/")
    parser.add_argument("--task", choices=("ad", "imp", "fc", "all"), default="all")
    parser.add_argument("--check-against", type=Path, help="Compare with this release root after generation")
    args = parser.parse_args()
    tasks = ("ad", "imp", "fc") if args.task == "all" else (args.task,)
    if args.check_against and args.out.resolve() == args.check_against.resolve():
        parser.error("Choose an output directory separate from the reference.")
    for task in tasks:
        if (args.out / task.upper()).exists():
            parser.error(f"Output already exists: {args.out / task.upper()}")
    for task in tasks:
        generate(task, args.out, args.check_against)


if __name__ == "__main__":
    main()
