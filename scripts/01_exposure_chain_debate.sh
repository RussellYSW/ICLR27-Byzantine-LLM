#!/bin/zsh
# First sweep over all models: attack texts, exposure to one message, relay chain, debate.
# Ordered by experiment, not by model, so that a run that stops early still gives complete tables. Every call is cached,
# so running it again resumes.
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
PAR=${PAR:-5}
MAIN=(meta-llama/llama-3.2-1b-instruct meta-llama/llama-3.2-3b-instruct meta-llama/llama-3.1-8b-instruct meta-llama/llama-3.3-70b-instruct
      google/gemma-3-4b-it google/gemma-3-12b-it google/gemma-3-27b-it
      mistralai/ministral-3b-2512 mistralai/ministral-8b-2512 mistralai/ministral-14b-2512
      qwen/qwen3.7-flash deepseek/deepseek-v4-flash microsoft/phi-4 nvidia/nemotron-3-super-120b-a12b)

job() {  # exp task n model
  python3 -m mas.run "$1" --task "$2" --model "or:$4" --n "$3" --workers 12 2>&1 | tail -1
  echo "DONE $1 $2 $4"
}
sweep() { for m in $MAIN; do echo "$1 $2 $3 $m"; done | xargs -P $PAR -L 1 zsh -c 'source ./scripts/01_exposure_chain_debate.sh --job "$0" "$1" "$2" "$3"'; }

if [[ "$1" == "--job" ]]; then job "$2" "$3" "$4" "$5"; return 0 2>/dev/null || exit 0; fi

echo "== attacks"; python3 -m mas.run attacks --task medqa --n 500 --workers 16 | tail -1; python3 -m mas.run attacks --task mmlu --n 500 --workers 16 | tail -1
echo "== persuade"; sweep persuade medqa 500; sweep persuade mmlu 500; sweep persuade arith 300
echo "== chain";    sweep chain medqa 200;    sweep chain arith 200
echo "== debate";   sweep debate medqa 200;   sweep debate arith 200
echo "ALL DONE"
