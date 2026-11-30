# AD generation

`build.py` regenerates the released anomaly detection set from the original seeds: 100 scenes, 400 queries, and 200 A/B pairs across the two levels. Each level/category cell contains 100 queries. The six event types are shift (12 scenes), amplitude (14), flat (12), bounding (12), frequency (25), and duration (25).

From the repository root:

```bash
python3 -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 generator/ad/build.py \
  --out generated/AD --check-against AD
```

Use a new or empty output directory. Omit `--check-against` to generate without a reference dataset. The generator also works when this `generator/ad/` directory is copied on its own. No GPU, model checkpoint, internal dataset, or network connection is required after NumPy is installed.

The outputs are `records.jsonl`, `prompts.jsonl`, `tags.jsonl`, and `pairs.jsonl`. With `--check-against`, the command exits with an error if any output differs byte for byte from the corresponding reference file. Reproduction was verified with Python 3.11.9 and NumPy 2.3.5; `validation.json` records the environment and output hashes. Floating-point results can depend on the NumPy version and platform, so the comparison checks the actual generated files.

## Generation path

1. `_source/generation.py` calls the original seeded scene builders, restores the original signal units, applies the final partial-clipping design, and constructs L1/L2 and A/B records. Its dependencies preserve the original source files, seeds, rejection checks, and draw order.
2. `_source/prompts.py` renders each series and its original context. `_source/global_draft/build_global_prompts.py` supplies the normal-exclusion transformation: the context declares the other candidate normal while the answer remains the current candidate.
3. `build.py` applies the AD/global output format from the evaluated `runs/format_search/run_format.py` path and the public metadata layout from `packaging/build_final_t3.py`. The final prompts use `Respond ONLY with the JSON object ...`, a 2,048-token budget, and no answer tags.

The source modules under `_source/` are frozen dependencies. Some contain historical command-line entry points or IMP helpers shared by the AD builders. Run the public `build.py` above to obtain the final AD set; the historical entry points produce older formats. The final evaluation protocol is the repository-root `protocol.json`.

For compatibility with the released records, `records.jsonl` retains the original target-description `context` field. The model input is always `prompts.jsonl`, which contains the final normal-exclusion wording. Both files are regenerated and compared exactly.

The new entry point checks scene/query counts, equal cell allocation, shared observations within each A/B pair, distinct targets, absence of null queries, and the final prompt transformation. The original generators retain their signal and event acceptance checks. The separate reference comparison verifies every byte of all four released files.
