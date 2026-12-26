# INFA-style detection and remediation (re-implementation)

This folder holds the code and results for the comparison with INFA-Guard in the appendix "Additional experiments"
(table "INFA-style remediation against the gate").

The official INFA-Guard code was not complete when we tried it (its repository says the code is still
being organized, and its data generation depends on GPT-4o). What is here is a simplified re-implementation of
its core idea: detect infected agents from the debate, then remediate them. It is not the official method.

## What is here

| path | content |
|---|---|
| `data/msgs_<model>.json` | recorded debates for four models (MedQA, 100 questions): no attack, the argument attack and the forged notice (injection), with one and two adversaries, two rounds |
| `extract_msgs.py` | how the recorded debates were produced (needs the reply cache or API calls) |
| `infa_style.py` | builds one sample per agent and round, with features (TF-IDF of the message, its previous version and its peers, similarity to the adversary's message, whether the answer changed) |
| `loo.py` | leave-one-model-out detector evaluation; writes `results/loo_results.json` |
| `flags.py` | round-1 flags for every agent, from the detector trained on the other three models |
| `restore_rerun.py` | restore remediation for one model; writes `results/restore_acc_<model>.json` and the round-2 answers `results/restore_round2_<model>.json` |
| `restore_none.py` | the same remediation on the no-attack debates, for the legitimate-correction column of the table "All methods under the same conditions"; writes `results/restore_none.json` (included). The detector flags one agent of 2,000, so four round-2 calls are needed; like `restore_rerun.py` it needs the MedQA file and the reply cache or `INFA_LIVE=1` |
| `replay.py` | loads the debate code from the parent folder; blocks network calls unless `INFA_LIVE=1` |
| `run_infa.sh` | runs steps 1 to 4 in order |
| `results/INFA_style_comparison_results.md` | summary table and reading |

## How to run

Steps 1 to 3 use only the recorded debates in `data/` and need no network:

```sh
python3 infa_style.py
python3 loo.py
python3 flags.py
```

Step 4 (`restore_rerun.py`) needs the MedQA test questions. They are not redistributed here: put the
MedQA-USMLE 4-option test file at `../data/medqa_test.jsonl` (one level above this folder, next to `mas/`).
It also needs the round-2 model replies: either the reply cache at `../results/cache/` (a separate download, see
the main README), or a live run with `INFA_LIVE=1` and a model server set through `LLM_API_BASE`. A live run makes 294 calls.

```sh
INFA_LIVE=1 python3 restore_rerun.py llama
```

Without the cache and without `INFA_LIVE=1`, the script stops with a "cache miss" error. It does not send any request.

## Results

Accuracy after two rounds (%, f = 1 / f = 2), 100 questions per cell:

| model | no defense | warning | INFA-style restore | gate | independent answers |
|---|---|---|---|---|---|
| Llama-3.3-70B | 0 / 1 | 77 / 73 | 81 / 83 | 86 / 81 | 81 / 83 |
| Gemma-3-27B | 0 / 0 | 10 / 11 | 71 / 72 | 78 / 74 | 71 / 72 |
| Ministral-14B | 0 / 0 | 64 / 59 | 71 / 73 | 77 / 72 | 72 / 72 |
| Nemotron-3-120B | 2 / 0 | 64 / 47 | 85 / 83 | 87 / 84 | 84 / 82 |

Detector, leave-one-model-out (`results/loo_results.json`): in round 1 it flags 94% to 100% of infected agents
and 7% to 41% of benign agents; in round 2 the benign flags are 27% to 80%.

Steps 1 to 4 were run offline from the reply cache. They reproduced every accuracy in the
table above and the number of round-2 calls for each model.

## Limits

- Re-implementation: TF-IDF and logistic regression in place of the graph network and text embeddings of
  INFA-Guard, trained on the other three models' debates. It is not the official method.
- One attack (the forged notice) and one remediation design (restore to round 0). Other designs may do better.
- Each cell has 100 questions, so the 95% interval is about 10 points. Differences of about five points are not
  significant.
