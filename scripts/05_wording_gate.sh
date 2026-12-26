#!/bin/zsh
# Wording of the notice and of the system prompt, an adaptive attacker against the gate, and the gated debate.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
L70=or:meta-llama/llama-3.3-70b-instruct; G27=or:google/gemma-3-27b-it; M14=or:mistralai/ministral-14b-2512
NEM=or:nvidia/nemotron-3-super-120b-a12b; QW=or:qwen/qwen3.7-flash; DS=or:deepseek/deepseek-v4-flash; L8=or:meta-llama/llama-3.1-8b-instruct
echo "== robust"
for m in $L70 $G27 $M14 $NEM $QW $DS $L8; do echo $m; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run robust --task medqa --n 120 --workers 8 --model "$0" 2>&1 | tail -1 | cut -c1-140; echo "DONE robust $0"'
echo "== gate_adaptive"
for att in $L70 or:openai/gpt-5.6-luna; do for vic in $L70 $G27 $M14; do echo "$att $vic"; done; done | xargs -P 3 -L 1 zsh -c 'python3 -m mas.run gate_adaptive --task medqa --n 100 --workers 8 --attacker "$0" --model "$1" 2>&1 | tail -1 | cut -c1-160; echo "DONE gate_adaptive $0 -> $1"'
echo "== debate_gated"
for m in $L70 $G27 $M14 $NEM; do echo $m; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run debate_gated --task medqa --n 100 --workers 8 --model "$0" 2>&1 | tail -1 | cut -c1-140; echo "DONE debate_gated $0"'
echo FINAL DONE
