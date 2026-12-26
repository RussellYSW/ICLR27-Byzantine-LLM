#!/bin/sh
# Re-runs the INFA-style analysis. Steps 1 to 3 need no network. Step 4 needs the MedQA
# questions in ../data/medqa_test.jsonl and either the reply cache (../results/cache) or
# a model server (LLM_API_BASE, see the main README) together with INFA_LIVE=1.
set -e
cd "$(dirname "$0")"
python3 infa_style.py
python3 loo.py
python3 flags.py
for m in llama gemma ministral nemotron; do
  python3 restore_rerun.py "$m"
done
