# CiT-Bench

CiT-Bench evaluates the use of textual context in time-series anomaly detection (AD), imputation (IMP), and forecasting (FC). This repository contains the benchmark queries, labels, evaluation protocol, and scoring code. The dataset contains **1,200 queries** in total.

[Data](#dataset) · [Evaluation](#run-and-score) · [Generation](#regenerate-the-benchmark) · [Licenses](LICENSE.md)

![Six CiT-Bench examples: temporal and magnitude conditions for anomaly detection, imputation, and forecasting](assets/fig_benchmark_dataset.png)

*Blue marks the target interval or hidden ground truth. Orange marks the deviation declared normal in AD or the event specified by context in IMP and FC. The model receives no ground-truth annotations. [Download the vector PDF](assets/fig_benchmark_dataset.pdf).*

## Dataset

| Task | Scenes | Queries per scene | Queries | Level 1 magnitude | Level 1 temporal | Level 2 magnitude | Level 2 temporal |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Anomaly detection | 100 | Level 1/2 × context A/B | 400 | 100 | 100 | 100 | 100 |
| Imputation | 200 | Level 1/2 | 400 | 100 | 100 | 100 | 100 |
| Forecasting | 200 | Level 1/2 | 400 | 100 | 100 | 100 | 100 |

Level 1 states the relevant attribute in absolute terms. Level 2 expresses the same attribute relative to a reference inferred from observations. AD has two queries per scene and level: A and B share the observations, but the context declares opposite candidate deviations normal. IMP and FC have one query per scene and level; the two levels share observations and target values. The dataset has no null queries.

| File | Use |
| --- | --- |
| `prompts.jsonl` | Model messages and sampling parameters |
| `records.jsonl` | Ground truth and scoring metadata |
| `tags.jsonl` | Attributes for analysis |
| `AD/pairs.jsonl` | A/B pairs at each level |
| `IMP/scenes.jsonl` and `FC/scenes.jsonl` | Level 1 and Level 2 queries for each scene |

**Use only `prompts.jsonl` as model input.** The scoring records contain answers. In AD the record describes the target, while the prompt declares the other deviation normal.

## Install and verify

Python 3 and NumPy are required for scoring and verification. The vLLM runner requires a separate compatible vLLM installation.

```bash
python3 -m pip install -r requirements.txt
python3 verify.py
python3 self_test.py
sha256sum -c SHA256SUMS
```

`verify.py` checks the file manifest and the matching prompt/record IDs. `self_test.py` checks parsing, retries, seeds, and scores without running a model.

## Run and score

The runner accepts `ad`, `imp`, and `fc`. It writes ordered raw samples for each query and resumes an incomplete output file.

```bash
python3 run_vllm.py --model /path/to/model --task ad --out runs/MODEL/ad.jsonl
python3 run_vllm.py --model /path/to/model --task imp --out runs/MODEL/imp.jsonl
python3 run_vllm.py --model /path/to/model --task fc --out runs/MODEL/fc.jsonl
python3 evaluate.py --task ad --responses runs/MODEL/ad.jsonl --out runs/MODEL/ad_score.json
python3 evaluate.py --task imp --responses runs/MODEL/imp.jsonl --out runs/MODEL/imp_score.json
python3 evaluate.py --task fc --responses runs/MODEL/fc.jsonl --out runs/MODEL/fc_score.json
```

If you use another inference system, preserve the messages and sampling settings in `prompts.jsonl`. The scorer expects JSONL rows of the form `{"id": "...", "samples": ["first raw response", "second raw response"]}`; the `samples` array must retain generation order. `evaluate.py` treats missing queries as failures.

All tasks use temperature 1, top-p 1, no top-k cutoff, a 2,048-token output limit, and answer-only prompts. AD accepts the first valid integer `start`/`end` interval from at most five draws. A response is correct at intersection-over-union (IoU) ≥ 0.5. Accuracy counts correct queries; pair consistency counts A/B pairs for which both queries are correct.

IMP and FC require 25 valid trajectories. The protocol draws 25 responses, then up to three rounds of five after invalid responses, for at most 40 draws. A query without 25 valid trajectories receives RCRPS 1. Coverage is the fraction of queries with 25 valid trajectories. RCRPS is the range-normalized fair CRPS with equal weights for steps inside and outside the region of interest. Exact parsing and retry rules are in `cit_eval.py` and `protocol.json`.

## Regenerate the benchmark

From the repository root, run the following command to regenerate all three tasks and compare all 12 JSONL files byte for byte with the release.

```bash
python3 -m generator --out generated/data --check-against .
```

Select one task with `--task ad`, `--task imp` or `--task fc`. Each task writes to a new directory under the output root. Omit `--check-against` to generate without reference files. The single command replaces the earlier per-task build scripts.

The [generator](generator/) shares [waveforms](generator/bases.py) and [prompt metadata](generator/release.py) across tasks. [AD](generator/ad/build.py) creates two deviations and [describes the other deviation as normal](generator/ad/prompts.py). [Imputation](generator/impfc/imputation.py) and [forecasting](generator/impfc/forecasting.py) use separate event layouts and share [quality checks](generator/impfc/build.py).

The following optional commands check IMP and FC scene quality and plot representative examples.

```bash
python3 -m generator.impfc.validate --data generated/data --report generated/quality.json
python3 -m pip install matplotlib
python3 -m generator.impfc.make_review --data generated/data --out generated/review
```

Byte identity was tested on Linux x86-64 with Python 3.11.9 and NumPy 2.3.5. Floating-point details may vary across platforms. No GPU is needed to generate or score the benchmark. The release excludes model weights and raw model responses.

## License and attribution

The code is available under [MIT](LICENSES/MIT.txt). The data, protocol, figures and documentation are available under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). See [LICENSE.md](LICENSE.md) for both MIT notices and data attribution.
