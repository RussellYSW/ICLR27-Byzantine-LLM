#!/bin/zsh
# The gate with other filter models on the 100 evaluation questions (forged notice and benign control).
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)
FILT=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it meta-llama/llama-3.1-8b-instruct)
for f in $FILT; do for v in $BIG; do echo "$v $f"; done; done | xargs -P 6 -L 1 zsh -c 'python3 -m mas.run filtswap --task medqa --model "or:$0" --filter "or:$1" --n 100 --workers 6 2>&1 | tail -1 | cut -c1-170; echo "DONE filtswap $0 via $1"'
echo FILTER SWAP DONE
