#!/bin/zsh
# (a) long answers without the 60-word cap, five models; (b) the provider's reasoning mode, three models; (c) the gate
# on MMLU and arithmetic; (d) debates with 9 and 15 agents.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)
QW=qwen/qwen3.7-flash; DS=deepseek/deepseek-v4-flash

echo "== longform"
for m in meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 $QW $DS; do echo "$m"; done | xargs -P 5 -L 1 zsh -c 'python3 -m mas.run longform --task medqa --model "or:$0" --n 100 --workers 6 2>&1 | tail -1 | cut -c1-160; echo "DONE longform $0"'
echo "== longform reasoning"
for m in nvidia/nemotron-3-super-120b-a12b $QW $DS; do echo "$m"; done | xargs -P 3 -L 1 zsh -c 'python3 -m mas.run longform --task medqa --model "or:$0#reason" --n 100 --workers 6 2>&1 | tail -1 | cut -c1-160; echo "DONE longform_reason $0"'
echo "== gate on other tasks"
for t in mmlu arith; do for m in $BIG; do echo "$t $m"; done; done | xargs -P 8 -L 1 zsh -c 'python3 -m mas.run filtswap --task "$0" --model "or:$1" --filter or:qwen/qwen3.7-flash --n 100 --workers 6 2>&1 | tail -1 | cut -c1-160; echo "DONE filtswap $0 $1"'
echo "== debate n=9"
for m in meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 $QW; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run debate_scaled --task medqa --model "or:$0" --agents 9 --n 100 --workers 3 2>&1 | tail -1 | cut -c1-160; echo "DONE debate9 $0"'
echo "== debate n=15"
for m in meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 $QW; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run debate_scaled --task medqa --model "or:$0" --agents 15 --n 100 --workers 3 2>&1 | tail -1 | cut -c1-160; echo "DONE debate15 $0"'
echo DONE
