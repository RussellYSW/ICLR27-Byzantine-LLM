#!/bin/zsh
# Two small ablations on the forged notice: 'tag' (a fixed sender tag that says no coordinator exists, content
# untouched) and 'gatealt' (the gate with DeepSeek-V4-flash as the filter). 100 MedQA questions, two seeds.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)
for m in $BIG; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run ablation --task medqa --model "or:$0" --n 100 --workers 8 2>&1 | tail -1 | cut -c1-160; echo "DONE ablation $0"'
echo ABLATION DONE
