#!/bin/zsh
# The debate runs used in the paper: eleven models, 100 questions per task. They replace the debate part of
# 01_exposure_chain_debate.sh, which was run before a bug in the result keys was fixed.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
MODELS=(meta-llama/llama-3.3-70b-instruct qwen/qwen3.7-flash google/gemma-3-27b-it mistralai/ministral-14b-2512 deepseek/deepseek-v4-flash
        meta-llama/llama-3.1-8b-instruct mistralai/ministral-8b-2512 nvidia/nemotron-3-super-120b-a12b meta-llama/llama-3.2-3b-instruct
        mistralai/ministral-3b-2512 microsoft/phi-4)
job() {
  python3 -m mas.run "$1" --task "$2" --model "or:$4" --n "$3" --workers 12 2>&1 | tail -1 | cut -c1-160
  echo "DONE $1 $2 $4"
}
if [[ "$1" == "--job" ]]; then job "$2" "$3" "$4" "$5"; return 0 2>/dev/null || exit 0; fi
sweep() { for m in $MODELS; do echo "$1 $2 $3 $m"; done | xargs -P 5 -L 1 zsh -c 'source ./scripts/02_debate.sh --job "$0" "$1" "$2" "$3"'; }
echo "== debate medqa"; sweep debate medqa 100
echo "== debate arith"; sweep debate arith 100
echo "DEBATE DONE"
