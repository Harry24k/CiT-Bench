"""Working directory of the build: Chronos shards under ROOT/data, outputs under ROOT/build."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("CIT_CORPUS_ROOT", Path(__file__).resolve().parent.parent)).resolve()
