#!/bin/zsh
# Faithful-paraphrase control for the gate, and the filter-hijack attack. Earlier levels are served from the cache.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)
for m in $BIG; do echo "$m"; done | xargs -P 4 -L 1 zsh -c 'python3 -m mas.run defend2 --task medqa --model "or:$0" --n 100 --workers 8 2>&1 | tail -1 | cut -c1-160; echo "DONE defend2 $0"'
echo PARA DONE
