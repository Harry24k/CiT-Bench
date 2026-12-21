# NeoTS

NeoTS adds a small vocabulary of time-series words to a language model and trains only their embeddings on **CiT-Corpus**. The language model stays frozen. For Qwen3.8-27B this is 204 vectors, or 1,044,480 trainable parameters.

[Corpus](#corpus) · [Install](#install) · [Train](#train) · [Use the words](#use-the-words) · [Method](#method)

## Corpus

CiT-Corpus is hosted on Hugging Face at [dbkim413/CiT-Corpus](https://huggingface.co/datasets/dbkim413/CiT-Corpus). It holds 3.4M examples in 31 tasks and 200,000 transcription examples that are added for NeoTS.

| Subset | Series | Tasks | Examples |
| --- | --- | ---: | ---: |
| `chronos` | Windows of the Chronos training corpus | 6 | 900,000 |
| `waveform` | Generated waveforms | 25 | 2,500,000 |
| `transcription` | Generated waveforms | 1 | 200,000 |

Each example has a system, user and assistant message. The user message marks every input series with `<ts>`, and the values are stored in `series`. The dataset card describes all fields.

## Install

```bash
cd NeoTS
python3 -m pip install -r requirements.txt
```

Install PyTorch for your CUDA version first. The language model and the corpus are downloaded from Hugging Face on first use.

## Train

```bash
torchrun --nproc_per_node 4 train.py --out runs/neots
```

The defaults follow the paper.

| Setting | Value |
| --- | --- |
| Language model | `Qwen/Qwen3.8-27B`, frozen, bfloat16 |
| Trainable parameters | 202 table rows and two scale vectors |
| Schedule | One epoch, 3,600,000 examples, global batch 128, 28,125 steps |
| Optimizer | AdamW, constant learning rate 1e-3, betas 0.9 and 0.95, no weight decay, gradient clipping at 1 |
| Loss | Cross-entropy of the answer tokens plus 0.1 times the norm penalty with target 1 |
| Curriculum | 100,000 transcription examples open the epoch |
| Presentation | Block and decimal list for the rows with `with_text`, block only for the others |

The global batch is `--batch-size` times the number of processes times `--grad-accum`. With four processes the default `--batch-size 32` gives 128. Each process holds the full language model, and batch 32 uses nearly all of a 141 GB GPU. If a batch does not fit in memory, halve `--batch-size` and double `--grad-accum`, for example `--batch-size 16 --grad-accum 2`.

`train.py` writes `train_config.json`, `log.jsonl` and the words at every `--save-every` steps to `--out`. Add `--resume` to the same command to continue from the last saved step. For a quick check on a small model:

```bash
python3 train.py --model Qwen/Qwen3.5-4B --out runs/check --batch-size 2 --limit 300 --max-steps 4
```

## Use the words

```python
import torch
from neots import NeoTS

model = NeoTS.from_pretrained("Qwen/Qwen3.8-27B", "runs/neots/final", device_map="auto")
messages = [{"role": "user", "content": "<ts>\nPredict the next 4 values of the series above."}]
print(model.generate(messages, series=[[0.12, 0.15, 0.17, 0.18, 0.21, 0.24]], max_new_tokens=64))
```

`mode="block+text"` also writes each series as a `Values:` line next to its block, and `mode="text"` writes the line only.

## Method

A series of N values enters the prompt as N + 3 positions.

```
<|vision_start|>  [scale]  [value] × N  <|vision_end|>
```

- **Scale.** `k` is the smallest integer with `10^k ≥ max|x|`, at least −2. The scale word is `e(k) = b + tanh(k / 3) · d`.
- **Values.** `z = x / 10^k` lies in [−1, 1]. A value word interpolates between the two neighbouring rows of a table on a grid of 201 points, so the value enters without rounding. A missing observation has its own row.
- **Delimiters.** The two delimiters are tokens of the language model and are not trained.
- **Answers.** The model answers in decimal text with `max(0, 4 − k)` decimals.

| File | Contents |
| --- | --- |
| [neots/codec.py](neots/codec.py) | Scale exponent, grid positions and number format |
| [neots/prompt.py](neots/prompt.py) | Rendering of a chat with series into model inputs |
| [neots/model.py](neots/model.py) | Embedding of the time-series words, loss and generation |
| [train.py](train.py) | Training loop |
