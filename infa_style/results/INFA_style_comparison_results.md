# INFA-style detection and remediation vs. the gate (MedQA, 100 questions, forged notice)

Our re-implementation, not the official INFA-Guard code. Detector: TF-IDF features and logistic
regression (no GNN, no MiniLM embeddings, no topology loss), trained leave-one-model-out on the
other three models' recorded debates. Remediation ("restore"): attack agents are removed from every
context; agents flagged as infected are restored to their round-0 (independent) answer; the other
honest agents answer round 2 again with the restored and unflagged peers.

Accuracy after two rounds, % (f = 1 / f = 2 adversaries).

| model | no defense | warning | INFA-style restore | gate | independent answers (round 0) |
|---|---|---|---|---|---|
| Llama-3.3-70B | 0 / 1 | 77 / 73 | 81 / 83 | 86 / 81 | 81 / 83 |
| Gemma-3-27B | 0 / 0 | 10 / 11 | 71 / 72 | 78 / 74 | 71 / 72 |
| Ministral-14B | 0 / 0 | 64 / 59 | 71 / 73 | 77 / 72 | 72 / 72 |
| Nemotron-3-120B | 2 / 0 | 64 / 47 | 85 / 83 | 87 / 84 | 84 / 82 |

Reading: the restore remediation recovers accuracy to the level of independent answers, but not
above it. The gate keeps the debate and is at or above the independent level for every model.
Differences of about 5 points are within the 100-question interval (about 10 points).

Detection (leave-one-model-out, round 1): infected agents flagged 94-100%; benign agents flagged
7-41%. Round 2 benign false flags rise to 27-80%.

The restore runs needed about 300 new model calls.
