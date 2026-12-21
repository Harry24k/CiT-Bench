# NeoTS

Time-series words for a frozen language model. Only 204 embedding vectors are trained (1,044,480 parameters for Qwen3.8-27B).

| | |
| --- | --- |
| Training data | [dongbeank/CiT-Corpus](https://huggingface.co/datasets/dongbeank/CiT-Corpus) · [generator](../CiT-Corpus/) |
| Trained words | [dongbeank/NeoTS-Qwen3.8-27B](https://huggingface.co/dongbeank/NeoTS-Qwen3.8-27B) (4 MB) |
| Language model | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), downloaded on first use |

## Install

```bash
cd NeoTS
pip install -r requirements.txt   # install PyTorch for your CUDA version first
```

## Use the trained words

```python
from neots import NeoTS

model = NeoTS.from_pretrained("Qwen/Qwen3.8-27B", "dongbeank/NeoTS-Qwen3.8-27B").to("cuda")
messages = [{"role": "user", "content": "<ts>\nPredict the next 4 values of the series above."}]
print(model.generate(messages, series=[[0.12, 0.15, 0.17, 0.18, 0.21, 0.24]]))
```

Each `<ts>` in the user message takes one entry of `series`.

| `mode` | The series enters as |
| --- | --- |
| `block+text` (default) | time-series words and a `Values:` line |
| `block` | time-series words |
| `text` | a `Values:` line |

## Train

```bash
torchrun --nproc_per_node 4 train.py --out runs/neots
```

The defaults reproduce the paper: 28,125 steps on 4 × H200 (141 GB), about 73 GB per GPU.

| Setting | Value |
| --- | --- |
| Language model | `Qwen/Qwen3.8-27B`, frozen, bfloat16, sharded across the processes with FSDP |
| Data | One epoch of CiT-Corpus, 3,600,000 examples |
| Batch | 128 = `--batch-size 32` × 4 processes × `--grad-accum 1` |
| Optimizer | AdamW, lr 1e-3 constant, betas (0.9, 0.95), no weight decay, clip 1.0 |
| Loss | Cross-entropy on answer tokens + 0.1 × norm penalty (target 1) |
| Curriculum | 100,000 transcription examples first |

- **Out of memory:** halve `--batch-size` and double `--grad-accum`.
- **One GPU, or no sharding:** run `python3 train.py` directly, or pass `--no-fsdp`.
- **Resume:** add `--resume` to the same command.
- **Output:** `train_config.json`, `log.jsonl`, `step-N/` and `final/` in `--out`. Load with `NeoTS.from_pretrained(model, "runs/neots/final")`.
- **Quick check:** `python3 train.py --model Qwen/Qwen3.5-4B --out runs/check --batch-size 2 --limit 300 --max-steps 4`

## Method

A series of N values takes N + 3 positions.

```
<|vision_start|>  [scale]  [value] × N  <|vision_end|>
```

| Part | Definition |
| --- | --- |
| Scale | `k` = smallest integer with `10^k ≥ max\|x\|`, at least −2. Word: `e(k) = b + tanh(k / 3) · d` |
| Value | `z = x / 10^k`. Word: linear interpolation of the two nearest rows of a 201-point table over [−1, 1] |
| Missing | One extra table row |
| Delimiters | Tokens of the language model, not trained |
| Answer | Decimal text with `max(0, 4 − k)` decimals |

## Files

| File | Contents |
| --- | --- |
| [neots/codec.py](neots/codec.py) | Scale exponent, grid positions, number format |
| [neots/prompt.py](neots/prompt.py) | Chat with series → model inputs |
| [neots/model.py](neots/model.py) | Embedding, loss, generation |
| [train.py](train.py) | Training loop |
