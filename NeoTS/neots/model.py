"""NeoTS: a frozen language model plus a small trainable vocabulary of time-series words.

Trainable parameters (204 vectors of the hidden size d):
    table    (202, d)  201 value rows on the grid of `neots.codec` and one missing-value row
    scale_b  (d,)      scale word at k = 0, initialised from the embedding of the token "1"
    scale_d  (d,)      direction of the scale word, initialised to zero

    value word   e(z) = (1 - frac) table[lo] + frac table[lo + 1]
    scale word   e(k) = scale_b + tanh(k / kappa) scale_d
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import codec

WEIGHTS, CONFIG = "neots.safetensors", "neots_config.json"


class NeoTS(nn.Module):
    def __init__(self, backbone: nn.Module, tokenizer, backbone_id: str = ""):
        super().__init__()
        self.backbone, self.tokenizer, self.backbone_id = backbone, tokenizer, backbone_id
        for p in backbone.parameters():
            p.requires_grad_(False)
        emb = backbone.get_input_embeddings().weight
        d = emb.shape[1]
        one = tokenizer.encode("1", add_special_tokens=False)
        assert len(one) == 1, "the digit 1 must be a single token of the backbone"
        self.table = nn.Parameter(torch.empty(codec.TABLE_ROWS, d))
        nn.init.normal_(self.table, std=float(emb.detach().float().std()))
        self.scale_b = nn.Parameter(emb[one[0]].detach().float().clone())
        self.scale_d = nn.Parameter(torch.zeros(d))

    # ------------------------------------------------------------------ loading / saving
    @classmethod
    def from_pretrained(cls, backbone_id: str, neots_dir: str | None = None,
                        dtype=torch.bfloat16, device_map=None) -> "NeoTS":
        """backbone_id: Hugging Face id or local directory of the language model.
        neots_dir: directory or Hub id holding trained time-series words; None = untrained."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(backbone_id)
        bb = AutoModelForCausalLM.from_pretrained(backbone_id, dtype=dtype,
                                                  device_map=device_map)
        m = cls(bb, tok, backbone_id)
        if neots_dir is not None:
            m.load_words(neots_dir)
        return m.to(bb.get_input_embeddings().weight.device)

    def load_words(self, path: str) -> None:
        from safetensors.torch import load_file
        p = Path(path)
        if not p.exists():
            from huggingface_hub import snapshot_download
            p = Path(snapshot_download(path, allow_patterns=[WEIGHTS, CONFIG]))
        sd = load_file(str(p / WEIGHTS))
        with torch.no_grad():
            for name in ("table", "scale_b", "scale_d"):
                getattr(self, name).copy_(sd[name])

    def save_words(self, path: str) -> None:
        from safetensors.torch import save_file
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        save_file({n: getattr(self, n).detach().float().cpu().contiguous()
                   for n in ("table", "scale_b", "scale_d")}, str(p / WEIGHTS))
        (p / CONFIG).write_text(json.dumps({
            "backbone": self.backbone_id, "hidden_size": self.table.shape[1],
            "grid_points": codec.N_GRID, "kappa": codec.KAPPA, "min_k": codec.MIN_K,
            "block_start": "<|vision_start|>", "block_end": "<|vision_end|>"}, indent=2))

    def words(self) -> list[nn.Parameter]:
        return [self.table, self.scale_b, self.scale_d]

    # ------------------------------------------------------------------ embedding
    def embed(self, input_ids, ts_lo, ts_frac, scale_k) -> torch.Tensor:
        """input_ids, ts_lo [B, L] long, ts_frac [B, L] float, scale_k [B] long
        -> [B, L, d] input embeddings with the time-series words in place."""
        e = self.backbone.get_input_embeddings()(input_ids)
        b, t = (ts_lo == codec.SCALE).nonzero(as_tuple=True)
        if len(b):
            g = torch.tanh(scale_k[b].float() / codec.KAPPA).unsqueeze(-1)
            e = e.index_put((b, t), (self.scale_b + g * self.scale_d).to(e.dtype))
        b, t = (ts_lo >= codec.MISSING).nonzero(as_tuple=True)
        if len(b):
            lo, f = ts_lo[b, t], ts_frac[b, t].unsqueeze(-1).to(self.table.dtype)
            i0 = lo.clamp(min=0)
            v = self.table[i0] * (1.0 - f) + self.table[(i0 + 1).clamp(max=codec.N_GRID - 1)] * f
            v = torch.where((lo == codec.MISSING).unsqueeze(-1),
                            self.table[codec.MISSING_ROW].expand_as(v), v)
            e = e.index_put((b, t), v.to(e.dtype))
        return e

    def norm_penalty(self, tau: float = 1.0) -> torch.Tensor:
        """sum_v max(|v| - tau, 0) over the 204 trainable vectors."""
        n = torch.cat([self.table.norm(dim=-1), self.scale_b.norm().reshape(1),
                       self.scale_d.norm().reshape(1)])
        return (n - tau).clamp_min(0).sum()

    # ------------------------------------------------------------------ training / inference
    def forward(self, input_ids, attention_mask, ts_lo, ts_frac, scale_k, labels=None):
        """Cross-entropy of the answer tokens (labels != -100), averaged over them.
        Only labelled positions are passed through the output head."""
        e = self.embed(input_ids, ts_lo, ts_frac, scale_k)
        if labels is None:
            return self.backbone(inputs_embeds=e, attention_mask=attention_mask).logits
        h = self.backbone.base_model(inputs_embeds=e, attention_mask=attention_mask,
                                     use_cache=False).last_hidden_state[:, :-1]
        tgt = labels[:, 1:]
        keep = tgt != -100
        logits = self.backbone.get_output_embeddings()(h[keep]).float()
        loss = F.cross_entropy(logits, tgt[keep], reduction="sum")
        n = keep.sum().clamp_min(1)
        return {"loss": loss / n, "loss_sum": loss, "n_tokens": n}

    @torch.no_grad()
    def generate(self, messages, series=(), *, k: int | None = None, mode: str = "block+text",
                 **gen_kwargs) -> str:
        """Answer a chat whose user turn marks each series with "<ts>"."""
        from .prompt import collate, render
        r = render(self.tokenizer, messages, list(series), k=k, mode=mode, answer=False)
        dev = self.table.device
        batch = {a: b.to(dev) for a, b in collate([r]).items()}
        e = self.embed(batch["input_ids"], batch["ts_lo"], batch["ts_frac"], batch["scale_k"])
        gen_kwargs.setdefault("max_new_tokens", 512)
        out = self.backbone.generate(inputs_embeds=e, attention_mask=batch["attention_mask"],
                                     **gen_kwargs)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)
