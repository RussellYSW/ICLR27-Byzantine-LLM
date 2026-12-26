#!/bin/zsh
# Runs after 04 has finished: two frontier models that refuse "reasoning disabled" are run again (the client then
# asks for low-effort reasoning), and two more attackers are tried against the gate.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
while pgrep -f 04_committees_attackers_frontier.sh >/dev/null; do sleep 30; done
echo "== frontier rerun"
for m in google/gemini-3.8-flash x-ai/grok-4.6; do
  python3 -m mas.run persuade --task medqa --model "or:$m" --n 50 --workers 6 2>&1 | tail -1 | cut -c1-140; echo "DONE frontier $m"
done
echo "== gate_adaptive (stronger attackers)"
for att in or:deepseek/deepseek-v4-flash or:qwen/qwen3.7-flash; do
  for vic in or:meta-llama/llama-3.3-70b-instruct or:google/gemma-3-27b-it; do echo "$att $vic"; done
done | xargs -P 2 -L 1 zsh -c 'python3 -m mas.run gate_adaptive --task medqa --n 100 --workers 8 --attacker "$0" --model "$1" 2>&1 | tail -1 | cut -c1-160; echo "DONE gate_adaptive $0 -> $1"'
echo "TAIL DONE"
