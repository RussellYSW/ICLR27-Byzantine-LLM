#!/bin/zsh
# Stronger attacks on the defenses: reworded notices against answer-only display and the keyword filter, an adaptive
# attacker against the keyword filter, and an adaptive attacker inside the debate (with and without the gate).
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
ATT=or:deepseek/deepseek-v4-flash
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)

echo "== defend2 (reworded notices x four ways of reading a peer message)"
for m in $BIG; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run defend2 --task medqa --model "or:$0" --n 100 --workers 6 2>&1 | tail -1 | cut -c1-160; echo "DONE defend2 $0"'

echo "== filter_adaptive (keyword filter)"
for m in meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it; do echo "$m"; done | xargs -P 2 -L 1 zsh -c 'python3 -m mas.run filter_adaptive --task medqa --model "or:$0" --attacker '"$ATT"' --level rule --n 100 --workers 6 2>&1 | tail -1 | cut -c1-160; echo "DONE filter_adaptive $0"'

echo "== debate_adaptive (gate, then no filter)"
for lvl in gate none; do
  for m in $BIG; do echo "$m $lvl"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run debate_adaptive --task medqa --model "or:$0" --attacker '"$ATT"' --level "$1" --n 100 --workers 4 2>&1 | tail -1 | cut -c1-160; echo "DONE debate_adaptive $0 $1"'
done
echo STRONGER DONE
