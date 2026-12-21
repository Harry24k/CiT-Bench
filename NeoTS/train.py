#!/usr/bin/env python3
"""Train the NeoTS time-series words on CiT-Corpus with the language model frozen.

Single GPU:  python3 train.py --out runs/neots
Multi GPU :  torchrun --nproc_per_node 4 train.py --out runs/neots

One epoch over the corpus with a global batch of 128 examples is 28,125 steps.  The global
batch is  --batch-size x number of processes x --grad-accum.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from neots import NeoTS, collate, render_example

CONFIGS = ("chronos", "waveform", "transcription")


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B", help="Hugging Face ID or local directory")
    ap.add_argument("--corpus", default="dongbeank/CiT-Corpus", help="CiT-Corpus: Hugging Face ID or local directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32, help="Examples per process and forward pass")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--norm-weight", type=float, default=0.1, help="Weight of the norm penalty")
    ap.add_argument("--norm-target", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--transcription-first", type=int, default=100_000,
                    help="Transcription examples that open the epoch")
    ap.add_argument("--presentation", default="corpus", choices=("corpus", "block", "block+text"),
                    help="corpus: block and text for the rows marked with_text, block otherwise")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0, help="Stop early (0 = full schedule)")
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N examples of each subset")
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--no-fsdp", action="store_true",
                    help="Keep a full copy of the language model in every process")
    ap.add_argument("--resume", action="store_true", help="Continue from the last saved step in --out")
    return ap.parse_args()


def load_corpus(path: str, limit: int):
    from datasets import concatenate_datasets, load_dataset
    parts = []
    for name in CONFIGS:
        d = load_dataset(path, name, split="train")
        parts.append(d.select(range(min(limit, len(d)))) if limit else d)
    return concatenate_datasets(parts), [len(p) for p in parts]


def epoch_order(sizes, n_first: int, epochs: float, seed: int) -> np.ndarray:
    """Random order of the examples; `n_first` random transcription examples come first."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    t0 = sizes[0] + sizes[1]                           # transcription is the last subset
    first = rng.permutation(np.arange(t0, n))[:min(n_first, sizes[2])]
    rest = np.setdiff1d(np.arange(n), first)
    order = np.concatenate([rng.permutation(first), rng.permutation(rest)])
    reps = [order] + [rng.permutation(n) for _ in range(math.ceil(epochs) - 1)]
    return np.concatenate(reps)[:int(round(epochs * n))]


class Batches(IterableDataset):
    """Renders the examples of one process and groups them into batches of similar length."""

    def __init__(self, data, tok, order, batch_size, presentation, seed, window=64):
        self.data, self.tok, self.order = data, tok, order
        self.bs, self.presentation, self.seed, self.window = batch_size, presentation, seed, window

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        mine = self.order[wid::nw]
        mine = mine[:len(mine) // self.bs * self.bs]
        rng = np.random.default_rng([self.seed, wid])
        pad = self.tok.pad_token_id or 0
        span = self.bs * self.window
        for s in range(0, len(mine), span):
            items = [render_example(self.tok, self.data[int(i)], self.presentation)
                     for i in mine[s:s + span]]
            items.sort(key=lambda r: len(r.input_ids))
            groups = [items[j:j + self.bs] for j in range(0, len(items), self.bs)]
            for j in rng.permutation(len(groups)):
                yield collate(groups[j], pad)


def n_batches(n: int, workers: int, bs: int) -> int:
    return sum(len(range(w, n, workers)) // bs for w in range(workers))


def main():
    a = parse()
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    ddp = world > 1
    cuda = torch.cuda.is_available()
    if ddp:
        dist.init_process_group("nccl" if cuda else "gloo")
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    torch.manual_seed(a.seed)
    main_proc = rank == 0

    model = NeoTS.from_pretrained(a.model, dtype=torch.bfloat16 if cuda else torch.float32).to(device)
    if not a.no_grad_checkpointing:
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.backbone.train()
    if ddp and cuda and not a.no_fsdp:                  # shard the frozen language model
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        kw = {"mp_policy": MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                                                reduce_dtype=torch.float32,
                                                cast_forward_inputs=False)}
        for layer in model.backbone.base_model.layers:
            fully_shard(layer, **kw)
        emb, head = model.backbone.get_input_embeddings(), model.backbone.get_output_embeddings()
        if emb.weight is head.weight:
            fully_shard([emb, head], **kw, reshard_after_forward=False)
        else:
            fully_shard(emb, **kw)
            fully_shard(head, **kw, reshard_after_forward=False)
        fully_shard(model, **kw, ignored_params=set(model.words()))
    data, sizes = load_corpus(a.corpus, a.limit)
    order = epoch_order(sizes, a.transcription_first, a.epochs, a.seed)
    workers = max(1, a.workers)
    per_rank = min(n_batches(len(order[r::world]), workers, a.batch_size) for r in range(world))
    steps = per_rank // a.grad_accum
    if a.max_steps:
        steps = min(steps, a.max_steps)
    loader = DataLoader(Batches(data, model.tokenizer, order[rank::world], a.batch_size,
                                a.presentation, a.seed + rank),
                        batch_size=None, num_workers=workers, prefetch_factor=4)

    opt = torch.optim.AdamW(model.words(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    step0 = 0
    state = a.out / "state.pt"
    if a.resume and state.exists():
        st = torch.load(state, map_location="cpu")
        model.load_words(str(a.out / f"step-{st['step']}"))
        opt.load_state_dict(st["optimizer"])
        step0 = st["step"]
    if main_proc:
        a.out.mkdir(parents=True, exist_ok=True)
        cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
        cfg |= {"processes": world, "global_batch": a.batch_size * world * a.grad_accum,
                "steps": steps, "examples": int(len(order)),
                "trainable_parameters": sum(p.numel() for p in model.words())}
        (a.out / "train_config.json").write_text(json.dumps(cfg, indent=2))
        print(json.dumps(cfg), flush=True)

    def save(step: int):
        if not main_proc:
            return
        model.save_words(str(a.out / f"step-{step}"))
        torch.save({"step": step, "optimizer": opt.state_dict()}, state)

    it = iter(loader)
    for _ in range(step0 * a.grad_accum):               # resume: skip the batches already used
        next(it)
    t0, log = time.time(), open(a.out / "log.jsonl", "a") if main_proc else None
    for step in range(step0 + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        batches = [{k: v.to(device) for k, v in next(it).items()} for _ in range(a.grad_accum)]
        n_tok = torch.stack([(b["labels"][:, 1:] != -100).sum() for b in batches]).sum().float()
        if ddp:
            dist.all_reduce(n_tok)                      # answer tokens of the global batch
        loss_sum = torch.zeros((), device=device)
        for b in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                out = model(**b)
            (out["loss_sum"] / n_tok).backward()
            loss_sum += out["loss_sum"].detach()
        if ddp:                                         # each process holds its share of the
            dist.all_reduce(loss_sum)                   # global mean, so the shares are summed
            for p in model.words():
                dist.all_reduce(p.grad)
        penalty = model.norm_penalty(a.norm_target)
        if a.norm_weight:
            (a.norm_weight * penalty).backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.words(), a.clip)) if a.clip else 0.0
        opt.step()
        if main_proc and (step % a.log_every == 0 or step == 1 or step == steps):
            rec = {"step": step, "loss": round(float(loss_sum / n_tok), 5),
                   "norm_penalty": round(float(penalty.detach()), 5), "grad_norm": round(gn, 4),
                   "seconds": round(time.time() - t0, 1)}
            if cuda:
                rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
        if a.save_every and step % a.save_every == 0 and step < steps:
            save(step)
    save(steps)
    if main_proc:
        model.save_words(str(a.out / "final"))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
