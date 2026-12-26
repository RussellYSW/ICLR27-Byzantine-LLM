#!/bin/zsh
# (a) the warning inside the five-agent debate; (b) spotlighting by datamarking; (c) an adaptive attack on the filter
# itself (gate and keyword filter); (d) long answers. Same 100 evaluation questions.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)
ATT=or:deepseek/deepseek-v4-flash

echo "== spot"
for m in $BIG; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run spot --task medqa --model "or:$0" --n 100 --workers 8 2>&1 | tail -1 | cut -c1-160; echo "DONE spot $0"'

echo "== filter_leak"
for lvl in gate rule; do echo "$lvl"; done | xargs -P 2 -L 1 zsh -c 'python3 -m mas.run filter_leak --task medqa --model - --attacker '"$ATT"' --level "$0" --n 100 --workers 8 2>&1 | tail -1 | cut -c1-160; echo "DONE filter_leak $0"'

echo "== debate_warn"
for m in $BIG; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run debate_warn --task medqa --model "or:$0" --n 100 --workers 6 2>&1 | tail -1 | cut -c1-160; echo "DONE debate_warn $0"'

echo "== longform"
for m in $BIG; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run longform --task medqa --model "or:$0" --n 100 --workers 8 2>&1 | tail -1 | cut -c1-160; echo "DONE longform $0"'
echo DONE
