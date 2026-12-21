"""Rendering of a CiT-Corpus example (or any chat with series) into model inputs.

A user message marks every series with the placeholder "<ts>".  `render` replaces each
placeholder by a block of N + 3 positions

    <|vision_start|>  [scale]  [value] x N  <|vision_end|>

where the two delimiters are ordinary tokens of the backbone and the N + 1 positions in
between are time-series words, embedded by `neots.model.NeoTS` and not by the tokenizer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import codec

TS = "<ts>"
BLOCK_START, BLOCK_END = "<|vision_start|>", "<|vision_end|>"
MODES = ("block", "block+text", "text", "corpus")


@dataclass
class Rendered:
    input_ids: np.ndarray     # (L,) int64; time-series positions hold `pad_id`
    ts_lo: np.ndarray         # (L,) int64; NOT_TS, SCALE, MISSING or the lower grid index
    ts_frac: np.ndarray       # (L,) float32
    scale_k: int
    prompt_len: int           # positions before the answer; labels start here


_SKEL: dict = {}


def chat_skeleton(tok) -> tuple[str, str, str, str]:
    """(before system, between system and user, after user up to the answer, after answer)
    of the tokenizer's chat template, with reasoning switched off."""
    key = id(tok)
    if key not in _SKEL:
        s, u, a = "\x00SYS\x00", "\x00USR\x00", "\x00AST\x00"
        msgs = [{"role": "system", "content": s}, {"role": "user", "content": u}]
        kw = {}
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
            kw = {"enable_thinking": False}
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": a}],
                                       tokenize=False, add_generation_prompt=False, **kw)
        if not full.startswith(prompt):          # template opens a reasoning span: close it
            prompt = full[:full.index(a)]
        head, rest = prompt.split(s)
        mid, tail = rest.split(u)
        end = full[len(prompt):].split(a)[1]
        _SKEL[key] = (head, mid, tail, end)
    return _SKEL[key]


def values_line(x, k: int) -> str:
    return "Values: " + codec.fmt_series(x, k)


def user_text(user: str, series, k: int, mode: str, text_first: bool = False) -> str:
    """Insert the decimal form of each series around / instead of its placeholder."""
    parts = user.split(TS)
    assert len(parts) == len(series) + 1, \
        f"{len(parts) - 1} <ts> placeholders but {len(series)} series"
    out = parts[0]
    for i, x in enumerate(series):
        line = values_line(x, k)
        if mode == "text":
            out += line
        elif mode == "block+text":
            out += (line + "\n" + TS) if text_first else (TS + "\n" + line)
        else:
            out += TS
        out += parts[i + 1]
    return out


def render(tok, messages, series, *, k: int | None = None, mode: str = "block+text",
           text_first: bool = False, answer: bool = True) -> Rendered:
    """messages: [{role, content}] with an optional system turn, one user turn and, when
    `answer`, the assistant turn used as the training target.
    series: one array per "<ts>" of the user turn.
    mode: "block" (series as time-series words), "block+text" (words and a `Values:` line),
          "text" (the `Values:` line only; no time-series word is produced)."""
    assert mode in MODES[:3], mode
    by_role = {m["role"]: m["content"] for m in messages}
    series = [np.asarray(x, dtype=np.float64) for x in series]
    if k is None:
        k = codec.scale_k(*series) if series else 0
    head, mid, tail, end = chat_skeleton(tok)
    user = user_text(by_role["user"], series, k, mode, text_first)
    text = head + by_role.get("system", "") + mid + user + tail
    segs = text.split(TS)
    blocks = [] if mode == "text" else series
    assert len(segs) == len(blocks) + 1
    enc = tok(segs, add_special_tokens=False)["input_ids"]
    start, stop = tok.convert_tokens_to_ids(BLOCK_START), tok.convert_tokens_to_ids(BLOCK_END)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids, lo, fr = list(enc[0]), [codec.NOT_TS] * len(enc[0]), [0.0] * len(enc[0])
    for i, x in enumerate(blocks):
        b, f = codec.quantize(x, k)
        ids += [start, pad] + [pad] * len(b) + [stop] + list(enc[i + 1])
        lo += [codec.NOT_TS, codec.SCALE] + b.tolist() + [codec.NOT_TS] \
            + [codec.NOT_TS] * len(enc[i + 1])
        fr += [0.0, 0.0] + f.tolist() + [0.0] + [0.0] * len(enc[i + 1])
    prompt_len = len(ids)
    if answer:
        tgt = tok([by_role["assistant"] + end], add_special_tokens=False)["input_ids"][0]
        ids += list(tgt)
        lo += [codec.NOT_TS] * len(tgt)
        fr += [0.0] * len(tgt)
    return Rendered(np.asarray(ids, np.int64), np.asarray(lo, np.int64),
                    np.asarray(fr, np.float32), int(k), prompt_len)


def render_example(tok, ex: dict, mode: str = "corpus") -> Rendered:
    """One CiT-Corpus row.  mode "corpus" uses the presentation stored with the row (the
    setting of the paper): block and text when `with_text`, block only otherwise."""
    if mode == "corpus":
        mode = "block+text" if ex["with_text"] else "block"
    return render(tok, ex["messages"], ex["series"], k=int(ex["scale_k"]), mode=mode,
                  text_first=bool(ex["text_first"]))


def collate(items: list[Rendered], pad_id: int = 0) -> dict:
    import torch
    n, L = len(items), max(len(r.input_ids) for r in items)
    ids = np.full((n, L), pad_id, np.int64)
    att = np.zeros((n, L), np.int64)
    lab = np.full((n, L), -100, np.int64)
    lo = np.full((n, L), codec.NOT_TS, np.int64)
    fr = np.zeros((n, L), np.float32)
    for i, r in enumerate(items):
        m = len(r.input_ids)
        ids[i, :m], att[i, :m], lo[i, :m], fr[i, :m] = r.input_ids, 1, r.ts_lo, r.ts_frac
        lab[i, r.prompt_len:m] = r.input_ids[r.prompt_len:]
    return {"input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(att),
            "labels": torch.from_numpy(lab), "ts_lo": torch.from_numpy(lo),
            "ts_frac": torch.from_numpy(fr),
            "scale_k": torch.tensor([r.scale_k for r in items], dtype=torch.long)}
