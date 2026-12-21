# CiT-Corpus

3.4M instruction–series–answer examples in 31 tasks, plus 200,000 transcription examples for NeoTS.

**Download:** [huggingface.co/datasets/dongbeank/CiT-Corpus](https://huggingface.co/datasets/dongbeank/CiT-Corpus) (3.5 GB, parquet)

```python
from datasets import load_dataset
ds = load_dataset("dongbeank/CiT-Corpus", "waveform", split="train")
```

| Subset | Series | Tasks | Examples |
| --- | --- | ---: | ---: |
| `chronos` | Windows of the Chronos training corpus | 6 | 900,000 |
| `waveform` | Generated waveforms | 25 | 2,500,000 |
| `transcription` | Generated waveforms | 1 | 200,000 |

Fields and the task list are in the [dataset card](https://huggingface.co/datasets/dongbeank/CiT-Corpus). Training code is in [NeoTS](../NeoTS/).

## Regenerate

This folder holds the generator. You only need it to rebuild or change the corpus.

```bash
pip install numpy pyarrow huggingface_hub
huggingface-cli download autogluon/chronos_datasets --repo-type dataset \
  --include "training_corpus/*" --local-dir data/chronos      # 85 GB, chronos subset only
W=32 bash build.sh                                             # about 5 minutes on 48 cores
```

Output: `build/release/data/{chronos,waveform,transcription}/<task>.parquet`. With the same inputs the files have the same content as the release (checked on Linux x86-64, Python 3.11, NumPy 2.3).

## Pipeline

| Step | Module | Result |
| --- | --- | --- |
| 1 | [corpus/manifest.py](corpus/manifest.py) | Windows from 40 of the 220 Chronos partitions, at most one per series |
| 2 | [corpus/generate_fc_imp.py](corpus/generate_fc_imp.py) | Forecasting and imputation |
| 3 | [corpus/passes/](corpus/passes/) | Counterfactual and constrained variants of step 2 |
| 4 | `corpus/generate_{legacy,reasoning,bridge,arith}.py` | 25 waveform tasks and transcription |
| 5 | [export.py](export.py) | Per-task row counts, `<ts>` placeholders, parquet |

| Shared module | Contents |
| --- | --- |
| [corpus/wavelib/](corpus/wavelib/) | 12 base patterns, 6 noise models |
| [corpus/amp.py](corpus/amp.py) | Amplitude `10^a`, `a ~ U(−2, 4)` |
| `corpus/compose_*.py`, [corpus/instruction_templates/](corpus/instruction_templates/) | Instruction and answer wording |
| [corpus/codec.py](corpus/codec.py) | Scale exponent, number format |
| [corpus/select.py](corpus/select.py) | Seeded row selection |

All draws are seeded per shard.

## License

Code: MIT. Data: CC BY 4.0. The `chronos` subset contains windows of [autogluon/chronos_datasets](https://huggingface.co/datasets/autogluon/chronos_datasets), whose sources carry their own licenses.
