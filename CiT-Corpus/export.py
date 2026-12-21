"""Write the released parquet files from the generated json.

    python3 export.py --json build/json --out build/release

Keeps 900,000 of the generated Chronos rows (fixed per-task counts, seeded), writes every
number list with ", " and stores each series as raw values behind a "<ts>" placeholder.
Output: <out>/data/{chronos,waveform,transcription}/<task>.parquet
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from corpus import codec
from corpus import select as RA
from corpus.text import PLACEHOLDER

SEP = ", "
TS = "<ts>"

# internal task name -> (released task name, family, config)
TASKS = {
    "forecasting": ("forecasting", "forecasting", "chronos"),
    "imputation": ("imputation_scattered", "imputation", "chronos"),
    "imp_gap_part": ("imputation_gap", "imputation", "chronos"),
    "fc_corrupt": ("counterfactual_forecasting", "counterfactual_continuation", "chronos"),
    "imp_corrupt": ("counterfactual_gap_filling", "counterfactual_continuation", "chronos"),
    "fc_constraint": ("constrained_forecasting", "constrained_forecasting", "chronos"),
    "caption_waveform": ("caption_waveform", "captioning", "waveform"),
    "caption_stat": ("caption_statistics", "captioning", "waveform"),
    "caption_noise": ("caption_noise", "captioning", "waveform"),
    "caption_full": ("caption_full", "captioning", "waveform"),
    "caption_composite": ("caption_composite", "captioning", "waveform"),
    "periodicity": ("caption_periodicity", "captioning", "waveform"),
    "treverse": ("time_reversal", "editing", "waveform"),
    "denoise_repair": ("spike_repair", "editing", "waveform"),
    "denoise_span": ("spike_repair_span", "editing", "waveform"),
    "positional_copy": ("copy_series", "multi_series_relations", "waveform"),
    "split": ("split_series", "multi_series_relations", "waveform"),
    "lead_lag": ("lead_lag", "multi_series_relations", "waveform"),
    "locate_subseq": ("locate_subsequence", "multi_series_relations", "waveform"),
    "continuation_match": ("continuation_match", "multi_series_relations", "waveform"),
    "multi_qa": ("multi_series_question", "multi_series_relations", "waveform"),
    "add_c": ("add_constant", "arithmetic_and_readout", "waveform"),
    "sub_c": ("subtract_constant", "arithmetic_and_readout", "waveform"),
    "mul": ("multiply", "arithmetic_and_readout", "waveform"),
    "negate": ("negate", "arithmetic_and_readout", "waveform"),
    "series_add": ("add_series", "arithmetic_and_readout", "waveform"),
    "series_sub": ("subtract_series", "arithmetic_and_readout", "waveform"),
    "value_readout": ("value_readout", "arithmetic_and_readout", "waveform"),
    "threshold_locate": ("first_index_above_threshold", "arithmetic_and_readout", "waveform"),
    "ref_future": ("known_future_covariate", "forecasting_with_covariates", "waveform"),
    "lead_indicator": ("leading_indicator", "forecasting_with_covariates", "waveform"),
    "ts2t": ("transcription", "transcription", "transcription"),
}

# rows kept per Chronos task, and the tasks that show a decimal list next to every block
FC = dict(json_dir="chronos",
          kind_cap="forecasting=200000,imputation=100000,imp_gap_part=100000,"
                   "imp_corrupt=100000,fc_corrupt=200000,fc_constraint=200000",
          dual_p="imputation=1.0,imp_gap_part=1.0,imp_corrupt=1.0", dual_order="coin")
RSN = dict(json_dir="waveform", kind_cap="", dual_p="",
           dual_order="fixed")

SCHEMA = pa.schema([
    ("id", pa.string()), ("task", pa.string()), ("family", pa.string()),
    ("messages", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
    ("series", pa.list_(pa.list_(pa.float64()))),
    ("target", pa.list_(pa.list_(pa.float64()))),
    ("scale_k", pa.int8()), ("with_text", pa.bool_()), ("text_first", pa.bool_()),
    ("meta", pa.string()),
])
META_DROP = {"values_txt", "values_2dp", "part", "layout", "style", "src_task", "full"}


def fmt_list(x, k: int) -> str:
    return SEP.join(codec.fmt_val(v, k) for v in np.asarray(x, float).ravel())


def fill_answer(asst: str, series_out, k: int) -> str:
    parts = asst.split(PLACEHOLDER)
    assert len(parts) == len(series_out) + 1, (len(parts), len(series_out))
    out = parts[0]
    for i, y in enumerate(series_out):
        out += fmt_list(y, k) + parts[i + 1]
    return out


def convert(r: dict, stem: str, ln: int, dual_p, dual_order) -> dict:
    name, family, _cfg = TASKS[r["task"]]
    k = RA.row_k(r)
    key = (stem, ln)
    dual = RA._dual_of(r, dual_p, key)
    tf = bool(dual and RA._text_first(r, dual_order, key))
    user = r["user"]
    assert user.count(PLACEHOLDER) == len(r["series_in"]), (stem, ln)
    assert TS not in user and TS not in r["asst"] and TS not in r["system"], (stem, ln)
    series = [[float(v) if v is not None else math.nan for v in x] for x in r["series_in"]]
    target = [[float(v) for v in y] for y in r["series_out"]]
    asst = fill_answer(r["asst"], target, k)
    meta = {a: b for a, b in (r.get("answer_meta") or {}).items() if a not in META_DROP}
    if r.get("truncated"):
        meta["truncated"] = True
    if r["task"] == "ts2t":                  # the answer of a transcription IS the input
        target = [list(series[0])]
        assert asst.endswith(fmt_list(series[0], k)), (stem, ln)
    return {
        "id": f"{stem}:{ln}", "task": name, "family": family,
        "messages": [{"role": "system", "content": r["system"]},
                     {"role": "user", "content": user.replace(PLACEHOLDER, TS)},
                     {"role": "assistant", "content": asst}],
        "series": series, "target": target, "scale_k": k,
        "with_text": bool(dual), "text_first": tf,
        "meta": json.dumps(meta, ensure_ascii=False, sort_keys=True),
    }


def do_shard(path: str, tmp: str, quota, dual_p, dual_order) -> dict:
    src = Path(path)
    keep = RA.keep_lines(str(src), quota, src.stem, RA.CAP_SEED) if quota else {}
    rows: dict[str, list] = {}
    with open(src) as f:
        for ln, line in enumerate(f):
            r = json.loads(line)
            kd = int(r["kind"])
            if kd in keep and ln not in keep[kd]:
                continue
            rec = convert(r, src.stem, ln, dual_p, dual_order)
            rows.setdefault(rec["task"], []).append(rec)
    out = {}
    for task, rs in rows.items():
        p = Path(tmp) / f"{task}@{src.stem}.parquet"
        pq.write_table(pa.Table.from_pylist(rs, schema=SCHEMA), p, compression="zstd")
        out[task] = len(rs)
    return out


def plan(cfg: dict, root: Path):
    d = root / cfg["json_dir"]
    shards = sorted(d.glob("*.jsonl"), key=lambda p: p.stem)
    kinds, counts = {}, {}
    for sp in sorted(d.glob("*.stats.json")):
        st = json.loads(sp.read_text())
        if "kinds" in st:
            kinds.update(st["kinds"])
        elif "kind" in st:
            kinds[str(st["kind"])] = st["task"]
        counts[sp.name[:-len(".stats.json")]] = RA.shard_kind_counts(st)
    caps = RA.parse_kind_cap(cfg["kind_cap"], kinds)
    quotas = RA.plan_caps({p.stem: counts[p.stem] for p in shards}, dict(caps),
                          RA.CAP_SEED, 0)[0] if caps else {}
    return [(str(s), quotas.get(s.stem) or None, RA.parse_dual_p(cfg["dual_p"]),
             cfg["dual_order"]) for s in shards]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="directory holding chronos/ and waveform/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-shards", type=int, default=0, help="smoke: first N shards per tier")
    a = ap.parse_args()
    out = Path(a.out)
    tmp = out / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    jobs = []
    for cfg in (FC, RSN):
        js = plan(cfg, Path(a.json))
        jobs += js[:a.limit_shards] if a.limit_shards else js
    counts: dict[str, int] = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(do_shard, p, str(tmp), q, dp, do) for p, q, dp, do in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            for t, n in f.result().items():
                counts[t] = counts.get(t, 0) + n
            if i % 20 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] rows so far {sum(counts.values()):,}", flush=True)
    cfg_of = {v[0]: v[2] for v in TASKS.values()}
    for task in sorted(counts):
        parts = sorted(tmp.glob(f"{task}@*.parquet"))
        dst = out / "data" / cfg_of[task]
        dst.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(dst / f"{task}.parquet", SCHEMA, compression="zstd") as w:
            n = 0
            for p in parts:
                t = pq.read_table(p)
                w.write_table(t, row_group_size=10_000)
                n += t.num_rows
        assert n == counts[task], (task, n, counts[task])
        for p in parts:
            p.unlink()
    tmp.rmdir()
    print(json.dumps(counts, indent=1), "\ntotal", sum(counts.values()))


if __name__ == "__main__":
    main()
