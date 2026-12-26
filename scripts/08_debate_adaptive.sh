#!/bin/zsh
# Adaptive attacker inside the five-agent debate, with and without the gate (all runs in parallel).
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
ATT=or:deepseek/deepseek-v4-flash
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)
for lvl in gate none; do
  for m in $BIG; do echo "$m $lvl"; done
done | xargs -P 8 -L 1 zsh -c 'python3 -m mas.run debate_adaptive --task medqa --model "or:$0" --attacker '"$ATT"' --level "$1" --n 100 --workers 5 2>&1 | tail -1 | cut -c1-160; echo "DONE debate_adaptive $0 $1"'
echo DEBATE ADAPTIVE DONE
