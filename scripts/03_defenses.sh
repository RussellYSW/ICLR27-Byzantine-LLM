#!/bin/zsh
# Exposure to one message under the warning, the gate, and both.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
MODELS=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b
        meta-llama/llama-3.1-8b-instruct mistralai/ministral-8b-2512 deepseek/deepseek-v4-flash qwen/qwen3.7-flash meta-llama/llama-3.2-3b-instruct)
for t n in medqa 200 arith 150; do
  echo "== defend $t"
  for m in $MODELS; do echo "$t $n $m"; done | xargs -P 3 -L 1 zsh -c 'python3 -m mas.run defend --task "$0" --model "or:$2" --n "$1" --workers 8 2>&1 | tail -1 | cut -c1-150; echo "DONE defend $0 $2"'
done
echo DEFEND DONE
