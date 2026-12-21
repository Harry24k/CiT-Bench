# CiT-Bench

CiT-Bench tests how time-series models use textual context. The benchmark contains **1,200 queries across 500 synthetic scenes**. Each scene appears under multiple descriptions, so the observations stay fixed as the context changes.

[Dataset](#dataset) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [Generation](#regenerate-the-benchmark) · [Training](#training) · [Licenses](LICENSE.md)

![Temporal and magnitude examples for anomaly detection, imputation and forecasting](assets/fig_benchmark_dataset.png)

*Blue marks the target interval or hidden ground truth. Orange marks the deviation declared normal in AD or the event specified by context in IMP and FC. [Download the figure as a PDF](assets/fig_benchmark_dataset.pdf).*

## Dataset

| Task | Scenes | Queries | Magnitude | Temporal |
| --- | ---: | ---: | --- | --- |
| [Anomaly detection](AD/) | 100 | 400 | Shift, amplitude, flat, clipping | Frequency, duration |
| [Imputation](IMP/) | 200 | 400 | Shift, amplitude, flat, bounding | Frequency, self-repetition, delay |
| [Forecasting](FC/) | 200 | 400 | Shift, amplitude, flat, bounding, trend rate | Frequency, self-repetition, delay |

Each task has 100 queries per combination of level and category. **Level 1** gives an explicit value, interval or index. **Level 2** refers to a quantity or pattern that the model must identify in the observations.

- **Anomaly detection (AD)** asks for the interval of one anomalous deviation. At each level, contexts A and B each declare a different deviation normal. The correct interval therefore changes between the two queries.
- **Imputation (IMP)** asks for a missing block given observations on both sides. The event affects a specified region of interest (RoI) inside the block.
- **Forecasting (FC)** asks for the next values of the target series. The RoI starts at the specified step and extends to the end of the forecast horizon.

For example, in [imputation scene `imp_shift_000`](IMP/prompts.jsonl), steps 55–78 are missing. Both levels describe the same event over steps 61–76 and share the same target values.

| Level | Excerpt from the context |
| --- | --- |
| 1 | “the whole pattern was shifted upward by 3.07 units” |
| 2 | “the whole pattern was shifted upward by a quarter of the usual range” |

### Files

**Pass only the `messages` field of each prompt to the model.** The other fields specify identifiers and generation settings. The records and tags contain information about the answers.

| File | Contents |
| --- | --- |
| `prompts.jsonl` | System and user messages, query IDs and sampling parameters |
| `records.jsonl` | Ground truth and scoring metadata |
| `tags.jsonl` | Event type, level, category and other attributes for analysis |
| [AD/pairs.jsonl](AD/pairs.jsonl) | A/B query IDs for each scene and level |
| [IMP/scenes.jsonl](IMP/scenes.jsonl) and [FC/scenes.jsonl](FC/scenes.jsonl) | Level 1 and Level 2 query IDs for each scene |

## Quick start

Run these checks on a CPU with Python and NumPy. The repository includes the generated data, so you can score responses without rebuilding the benchmark.

```bash
git clone https://github.com/Harry24k/CiT-Bench.git
cd CiT-Bench
python3 -m pip install -r requirements.txt
python3 verify.py
python3 self_test.py
```

[verify.py](verify.py) checks file hashes, query IDs, scene assignments and the balance of levels and categories. [self_test.py](self_test.py) tests the parsers, retries, seeds and scores with known answers and missing responses. On Linux, `sha256sum -c SHA256SUMS` also checks the release files.

## Evaluation

### Run a model

[run_vllm.py](run_vllm.py) supports text-input models compatible with vLLM. Install vLLM separately and replace `/path/to/model` with a local checkpoint or model ID. The runner can resume a partial run if the metadata matches. Use a fresh output path after a change to the release manifest.

```bash
python3 run_vllm.py --model /path/to/model --task ad --out runs/MODEL/ad.jsonl
python3 run_vllm.py --model /path/to/model --task imp --out runs/MODEL/imp.jsonl
python3 run_vllm.py --model /path/to/model --task fc --out runs/MODEL/fc.jsonl
```

For other inference engines, preserve the messages and sampling settings in `prompts.jsonl`. Follow the seed and retry rules in [protocol.json](protocol.json) and [cit_eval.py](cit_eval.py). Save one JSON object per query with all raw responses in generation order. Here is an example with a single valid AD response.

```json
{"id":"ad_shift_000_L1_A","samples":["{\"start\":31,\"end\":39}"]}
```

### Score responses

```bash
python3 evaluate.py --task ad --responses runs/MODEL/ad.jsonl --out runs/MODEL/ad_score.json
python3 evaluate.py --task imp --responses runs/MODEL/imp.jsonl --out runs/MODEL/imp_score.json
python3 evaluate.py --task fc --responses runs/MODEL/fc.jsonl --out runs/MODEL/fc_score.json
```

[evaluate.py](evaluate.py) reports results by level and category, overall scores and per-query scores. Missing queries count as failures. All tasks use answer-only prompts, temperature 1, top-p 1, no top-k cutoff and a limit of 2,048 new tokens per response.

- **AD** uses the first valid interval from up to five draws. Indices start at zero and include both endpoints. A query is correct if the intersection over union with the target is at least 0.5. Accuracy is the fraction of correct queries. Consistency is the fraction of A/B pairs with two correct answers.
- **IMP and FC** use the first 25 valid trajectories. After the initial 25 draws, the runner retries in up to three rounds of five if necessary. Coverage is the fraction of queries with a complete ensemble. RCRPS gives equal weight to the mean fair CRPS inside and outside the RoI and normalizes by the observed range. The overall mean includes a score of 1 for each incomplete ensemble.

## Regenerate the benchmark

Run this command from the repository root to regenerate all three tasks and compare all 12 JSONL files byte for byte with the release.

```bash
python3 -m generator --out generated/data --check-against .
```

Select a single task with `--task ad`, `--task imp` or `--task fc`. Each task needs a new output directory under the output root. Omit `--check-against` to generate without a reference copy.

The [generator](generator/) shares [waveforms](generator/bases.py) and [prompt metadata](generator/release.py) across tasks. The [AD generator](generator/ad/build.py) creates two deviations and [describes one as normal](generator/ad/prompts.py). [Imputation](generator/impfc/imputation.py) and [forecasting](generator/impfc/forecasting.py) use separate event layouts and share [quality checks](generator/impfc/build.py).

To check the quality of IMP and FC scenes and plot examples, run the optional commands below. Only the plots require Matplotlib.

```bash
python3 -m generator.impfc.validate --data generated/data --report generated/quality.json
python3 -m pip install matplotlib
python3 -m generator.impfc.make_review --data generated/data --out generated/review
```

We verified byte identity on Linux x86-64 with Python 3.11.9 and NumPy 2.3.5. Floating-point details may vary across platforms. The release excludes model weights and raw model responses.

## Training

| | Link | Folder |
| --- | --- | --- |
| CiT-Corpus, 3.6M training examples | [dongbeank/CiT-Corpus](https://huggingface.co/datasets/dongbeank/CiT-Corpus) | [CiT-Corpus/](CiT-Corpus/) (generator) |
| NeoTS words for Qwen3.8-27B | [dongbeank/NeoTS-Qwen3.8-27B](https://huggingface.co/dongbeank/NeoTS-Qwen3.8-27B) | [NeoTS/](NeoTS/) (training and inference code) |

## Licenses

The code is available under [MIT](LICENSES/MIT.txt). The data, protocol, figures and documentation are available under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). [LICENSE.md](LICENSE.md) explains the scope of each copyright notice and how to credit the data.
