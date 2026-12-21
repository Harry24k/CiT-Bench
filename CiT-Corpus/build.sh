#!/usr/bin/env bash
# Regenerate CiT-Corpus.  Needs the two Chronos training corpora under data/chronos (see README).
#   W=32 OUT=build bash build.sh
set -e
cd "$(dirname "$0")"
W=${W:-24}
OUT=${OUT:-build}

# Chronos windows: 40 of the 220 partitions, at most one window per series
python3 -m corpus.manifest --tier fi_v7 --imp-window 32 128 --shards 40 --out-root "$OUT/manifests" --workers "$W"
python3 -m corpus.generate_fc_imp --manifest-dir "$OUT/manifests/fi_v7/train" --out-dir "$OUT/json/chronos" --workers "$W"
python3 -m corpus.passes.corrupt --json-dir "$OUT/json/chronos" --n-per-variant 60000      # counterfactual tasks
python3 -m corpus.passes.constraint --json-dir "$OUT/json/chronos" --n-per-variant 48000   # constrained forecasting

# generated waveforms: 25 tasks and transcription
for G in legacy reasoning bridge arith; do
  python3 -m corpus.generate_$G --out-dir "$OUT/json/waveform" --workers "$W" --amp-mode logk
done

python3 export.py --json "$OUT/json" --out "$OUT/release" --workers "$W"
