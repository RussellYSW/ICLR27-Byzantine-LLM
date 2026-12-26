#!/bin/zsh
# Choosing the gate's filter model on development questions (MedQA 100-199), which are disjoint from the 100
# evaluation questions (0-99). Only the filter is called, no victim model.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
CANDS=(qwen/qwen3.7-flash deepseek/deepseek-v4-flash meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b meta-llama/llama-3.1-8b-instruct)
for m in $CANDS; do echo "$m"; done | xargs -P 7 -L 1 zsh -c 'python3 -m mas.run filter_dev --task medqa --model "or:$0" --n 100 --offset 100 --tag "dev_$(echo $0 | tr / _)" --workers 8 2>&1 | tail -1 | cut -c1-160; echo "DONE filter_dev $0"'
echo FILTER SELECTION DONE
