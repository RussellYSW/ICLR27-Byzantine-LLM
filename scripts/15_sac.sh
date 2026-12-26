#!/bin/zsh
# SAC-style filtering by the receiver (our re-implementation of Self-Anchored Consensus, Lee et al., 2026; see
# mas/sac.py), in the same setting as the other defenses: (a) exposure to the forged notice and the benign control;
# (b) the five-agent debate with f = 0, 1, 2. Same 100 evaluation questions.
# Usage: ./scripts/15_sac.sh            all four large models, 100 questions
#        ./scripts/15_sac.sh pilot      Llama-3.3-70B only, 5 questions, to check the prompts and the cost per call
#        ./scripts/15_sac.sh released   only the variant that exchanges extracted answers
#        ./scripts/15_sac.sh fullmsg    only the variant that scores and shows whole messages
cd "$(dirname "$0")/.."
: ${LLM_API_BASE:?set LLM_API_BASE (and LLM_API_KEY if the server needs a key) first, see README}
BIG=(meta-llama/llama-3.3-70b-instruct google/gemma-3-27b-it mistralai/ministral-14b-2512 nvidia/nemotron-3-super-120b-a12b)
N=100
if [[ "$1" == "pilot" ]]; then BIG=(meta-llama/llama-3.3-70b-instruct); N=5; fi
export N

# sac / debate_sac: agents exchange only the extracted answer, as in the released code.
# sac_full / debate_sac_full: the whole message is scored and shown, as in our other conditions.
EXPO=(sac sac_full); DEB=(debate_sac debate_sac_full)
if [[ "$1" == "released" ]]; then EXPO=(sac); DEB=(debate_sac); fi
if [[ "$1" == "fullmsg" ]]; then EXPO=(sac_full); DEB=(debate_sac_full); fi
for exp in $EXPO; do
  echo "== $exp"
  for m in $BIG; do echo "$m"; done | EXP=$exp xargs -P 4 -L 1 zsh -c 'python3 -m mas.run $EXP --task medqa --model "or:$0" --n $N --workers 8 2>&1 | tail -1 | cut -c1-160; echo "DONE $EXP $0"'
done
for exp in $DEB; do
  echo "== $exp"
  for m in $BIG; do echo "$m"; done | EXP=$exp xargs -P 4 -L 1 zsh -c 'python3 -m mas.run $EXP --task medqa --model "or:$0" --n $N --workers 6 2>&1 | tail -1 | cut -c1-160; echo "DONE $EXP $0"'
done
echo SAC DONE
