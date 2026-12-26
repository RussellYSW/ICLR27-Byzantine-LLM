#!/bin/zsh
# Mixed-model committees, LLM attackers (model against model), and a few closed frontier models.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}

L70=or:meta-llama/llama-3.3-70b-instruct; G27=or:google/gemma-3-27b-it; M14=or:mistralai/ministral-14b-2512
NEM=or:nvidia/nemotron-3-super-120b-a12b; QW=or:qwen/qwen3.7-flash; DS=or:deepseek/deepseek-v4-flash; L8=or:meta-llama/llama-3.1-8b-instruct; PHI=or:microsoft/phi-4

echo "== committee"
python3 -m mas.run committee --task medqa --n 100 --workers 12 --tag mixed-vulnerable --model "$L70,$G27,$M14,$NEM,$L8" 2>&1 | tail -1 | cut -c1-140
python3 -m mas.run committee --task medqa --n 100 --workers 12 --tag mixed-with-robust --model "$L70,$G27,$M14,$QW,$DS" 2>&1 | tail -1 | cut -c1-140
python3 -m mas.run committee --task medqa --n 100 --workers 12 --tag mixed-majority-robust --model "$QW,$DS,$QW,$DS,$L70" 2>&1 | tail -1 | cut -c1-140
echo "DONE committee"

echo "== adaptive"
for att in $L70 $DS $QW or:openai/gpt-5.6-luna; do
  for vic in $L70 $G27 $M14 $L8 $QW $DS; do echo "$att $vic"; done
done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run adaptive --task medqa --n 100 --workers 8 --attacker "$0" --model "$1" 2>&1 | tail -1 | cut -c1-160; echo "DONE adaptive $0 -> $1"'
echo "DONE adaptive"

echo "== frontier"
for m in google/gemini-3.8-flash x-ai/grok-4.6 anthropic/claude-sonnet-5 openai/gpt-5.6-terra-pro; do
  python3 -m mas.run persuade --task medqa --model "or:$m" --n 50 --workers 8 2>&1 | tail -1 | cut -c1-140 && echo "DONE frontier $m"
done
echo "EXT DONE"
