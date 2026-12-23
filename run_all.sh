#!/usr/bin/env bash
# Runs every stage in order; finished stages are skipped. LLM labeling is never started
# here: run `src/llm_labels.py --pilot|--full --confirm` by hand (it uses Claude plan limits).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
$PY src/data.py
$PY src/split.py
$PY src/crowd_truth.py
$PY src/embed.py
if [ -f outputs/llm_cache.jsonl ]; then
  $PY src/llm_labels.py --finalize
  $PY src/compare_truths.py
fi
$PY -m pytest -q tests
$PY src/train.py
$PY src/evaluate.py
$PY src/figures.py
