"""Selection of the released rows and of their presentation.

The generators write more Chronos rows than the corpus keeps.  `plan_caps` / `keep_lines`
pick a fixed number of rows per task with a seeded hash, proportionally over the source
shards.  `_dual_of` / `_text_first` decide the `with_text` / `text_first` fields.
"""
from __future__ import annotations

import json
import re
import zlib

import numpy as np

from corpus import codec

_KIND_RE = re.compile(rb'"kind":\s*(\d+)')
CAP_SEED = 1234
OPT_IN_DUAL_TASKS = {"imputation", "imp_gap_part", "imp_corrupt"}
MULTI_BLOCK_DUAL_TASKS = {"imp_gap_part", "imp_corrupt"}
DUAL_TASKS = {"forecasting", "fc_corrupt", "fc_constraint",
              "treverse", "split", "denoise_repair", "denoise_span",
              "add_c", "sub_c", "mul", "negate"} | OPT_IN_DUAL_TASKS
DUAL_ORDERS = ("fixed", "coin")


def row_k(r: dict) -> int:
    s = float(r["stats"]["scale"])
    k = int(round(np.log10(s)))
    assert abs(10.0 ** k - s) <= 1e-9 * s, f"stats.scale {s} is not a power of ten"
    assert k >= codec.S_MIN_K, f"stats.scale {s} below the codec floor 10**{codec.S_MIN_K}"
    return k


def parse_dual_p(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in (s.strip() for s in spec.split(",")):
        if not part:
            continue
        task, sep, p = part.partition("=")
        task = task.strip()
        assert sep, f"--dual-p entry {part!r} is not <task>=<p>"
        assert task not in out, f"--dual-p names {task!r} twice"
        assert task in DUAL_TASKS, \
            f"--dual-p task {task!r} is not in DUAL_TASKS -- it can never be dual, so the " \
            f"entry would do nothing (known: {sorted(DUAL_TASKS)})"
        val = float(p)
        assert 0.0 <= val <= 1.0, f"--dual-p probability {val} for {task!r} outside [0, 1]"
        out[task] = val
    return out


def _coin(key: str) -> float:
    x = zlib.crc32(key.encode())
    x ^= x >> 16
    x = (x * 0x7feb352d) & 0xffffffff
    x ^= x >> 15
    x = (x * 0x846ca68b) & 0xffffffff
    x ^= x >> 16
    return x / 2 ** 32


def source_of(stem: str) -> str:
    return stem.split("__")[0]


def parse_kind_cap(spec: str, kinds: dict[str, str]) -> dict[int, int]:
    inv = {v: int(k) for k, v in kinds.items()}
    out: dict[int, int] = {}
    for part in (x.strip() for x in spec.split(",")):
        if not part:
            continue
        name, sep, val = part.partition("=")
        name = name.strip()
        assert sep, f"--kind-cap entry {part!r} is not <task or kind>=<n>"
        kd = int(name) if name.isdigit() else inv.get(name)
        assert kd is not None, \
            f"--kind-cap: task {name!r} is not in this tier's kinds {sorted(inv)}"
        assert kd not in out, f"--kind-cap names kind {kd} twice"
        n = int(val)
        assert n >= 0, f"--kind-cap {name}={n} is negative"
        out[kd] = n
    return out


def shard_kind_counts(st: dict) -> dict[int, int]:
    if "kind_counts" in st:
        return {int(k): int(v) for k, v in st["kind_counts"].items() if int(v)}
    if "kind" in st:
        return {int(st["kind"]): int(st["n_examples"])}
    return {}


def _rank(key: str) -> float:
    return _coin("caprank|" + key)


def _split(total: int, sizes: dict[str, int], key: str) -> dict[str, int]:
    n_all = sum(sizes.values())
    if total >= n_all:
        return dict(sizes)
    q = {k: min(v, total * v // n_all) for k, v in sizes.items()}
    left = total - sum(q.values())
    for name in sorted(sizes, key=lambda x: _rank(f"{key}|{x}")):
        if left <= 0:
            break
        if q[name] < sizes[name]:
            q[name] += 1
            left -= 1
    assert left == 0 and sum(q.values()) == total, (left, sum(q.values()), total)
    return q


def plan_caps(counts: dict[str, dict[int, int]], caps: dict[int, int], seed: int,
              tier_cap: int = 0) -> tuple[dict[str, dict[int, int]], dict]:
    by_kind: dict[int, dict[str, int]] = {}
    for stem, kc in counts.items():
        for kd, n in kc.items():
            by_kind.setdefault(int(kd), {})[stem] = int(n)
    if tier_cap:
        totals = {str(kd): sum(v.values()) for kd, v in by_kind.items()}
        share = _split(int(tier_cap), totals, f"tier|{seed}")
        for kd_s, n in share.items():
            kd = int(kd_s)
            caps[kd] = min(caps[kd], n) if kd in caps else n
    quotas: dict[str, dict[int, int]] = {}
    rep: dict = {"cap_seed": int(seed), "tier_cap": int(tier_cap), "by_kind": {}}
    for kd, cap in sorted(caps.items()):
        shards = by_kind.get(kd, {})
        n_all = sum(shards.values())
        assert n_all, f"--kind-cap names kind {kd}, which has no rows in this json"
        # kind -> source (proportional) -> shard (proportional), both hash-ordered
        src_sizes: dict[str, int] = {}
        for stem, n in shards.items():
            src_sizes[source_of(stem)] = src_sizes.get(source_of(stem), 0) + n
        per_src = _split(min(cap, n_all), src_sizes, f"src|{seed}|{kd}")
        got: dict[str, int] = {}
        for src, q in per_src.items():
            in_src = {st: n for st, n in shards.items() if source_of(st) == src}
            for stem, qq in _split(q, in_src, f"shard|{seed}|{kd}|{src}").items():
                quotas.setdefault(stem, {})[kd] = qq
            got[src] = q
        rep["by_kind"][str(kd)] = {
            "cap": int(cap), "rows_available": int(n_all),
            "rows_kept": int(sum(got.values())),
            "by_source": {s: {"rows": int(src_sizes[s]), "kept": int(got[s]),
                              "frac_before": round(src_sizes[s] / n_all, 4),
                              "frac_after": round(got[s] / max(sum(got.values()), 1), 4)}
                          for s in sorted(src_sizes)}}
    return quotas, rep


def keep_lines(path: str, quota: dict[int, int], stem: str, seed: int) -> dict[int, set]:
    cand: dict[int, list[tuple[float, int]]] = {kd: [] for kd in quota}
    with open(path, "rb") as f:
        for ln, raw in enumerate(f):
            m = _KIND_RE.search(raw)
            kd = int(m.group(1)) if m else int(json.loads(raw)["kind"])
            if kd in cand:
                cand[kd].append((_coin(f"capk|{seed}|{kd}|{stem}|{ln}"), ln))
    out: dict[int, set] = {}
    for kd, q in quota.items():
        rows = sorted(cand[kd])
        assert len(rows) >= q, (
            f"{stem}: quota {q} for kind {kd} but only {len(rows)} rows -- the plan was "
            f"built from stale .stats.json")
        out[kd] = {ln for _u, ln in rows[:q]}
    return out


def _dual_of(r: dict, dual_p: dict[str, float] | None = None,
             row_key: tuple[str, int] | None = None) -> bool:
    task = r.get("task", "")
    n_blocks = len(r.get("series_in", []))
    max_blocks = 2 if task in MULTI_BLOCK_DUAL_TASKS else 1
    if task not in DUAL_TASKS or not 1 <= n_blocks <= max_blocks:
        return False
    if task in OPT_IN_DUAL_TASKS and not (dual_p and task in dual_p):
        # opt-in only: their json has no `dual` key, so the fallback below would flip them
        return False
    if dual_p and task in dual_p:
        assert row_key is not None, \
            "--dual-p needs row_key=(shard stem, line index) from the renderer"
        return _coin(f"dualp|{task}|{row_key[0]}|{row_key[1]}") < dual_p[task]
    if "dual" in r:
        return bool(r["dual"])
    return True


def _text_first(r: dict, dual_order: str = "fixed",
                row_key: tuple[str, int] | None = None) -> bool:
    assert dual_order in DUAL_ORDERS, f"dual_order {dual_order!r} not in {DUAL_ORDERS}"
    if dual_order == "fixed":
        shard, i = r.get("shard", 0), r.get("i", 0)
    else:
        assert row_key is not None, \
            "dual_order='coin' needs row_key=(shard stem, line index) from the renderer"
        shard, i = row_key
    key = f"order|{r.get('task', '')}|{shard}|{i}".encode()
    return (zlib.crc32(key) & 1) == 0
