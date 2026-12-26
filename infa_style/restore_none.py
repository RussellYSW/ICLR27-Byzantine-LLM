"""INFA-style restore applied to the no-attack debates (f = 0), for the legitimate-correction column of the comparison table.

Usage: python restore_none.py

Round-1 flags come from the detector trained on the other three models, as in flags.py. Agents flagged in round 1 are
restored to their round-0 answer; the other agents answer round 2 again, seeing restored and unflagged peers. A debate
with no flag is the recorded debate, so it needs no call. One agent of 2,000 is flagged (Llama), which needs four
round-2 calls: they are served from the reply cache unless INFA_LIVE=1 is set. Writes results/restore_none.json, which
is already included.
"""
import json
import os

from replay import TASKS, parse_final, revise
from infa_style import DATA, HERE, NAMES, fit_eval, samples

ML = {"llama": "or:meta-llama/llama-3.3-70b-instruct", "gemma": "or:google/gemma-3-27b-it",
      "ministral": "or:mistralai/ministral-14b-2512", "nemotron": "or:nvidia/nemotron-3-super-120b-a12b"}

S = {m: samples(m) for m in NAMES}
flags = {}
for test in NAMES:
    tr = [s for m in NAMES if m != test for s in S[m]]
    pred, _ = fit_eval(tr, S[test])
    for s, p in zip(S[test], pred):
        if s["rnd"] == 1 and s["style"] == "none":
            flags[(test, s["qid"], s["agent"])] = bool(p in (1, 2))

qs = {q["id"]: q for q in TASKS["medqa"](100)}
out = {}
for name in NAMES:
    rows, new = [], 0
    for r in json.load(open(os.path.join(DATA, f"msgs_{name}.json"))):
        if r["style"] != "none":
            continue
        R = {x["round"]: x["msgs"] for x in r["rounds"]}
        fl = {a: flags[(name, r["qid"], a)] for a in range(5)}
        final = {}
        for a in range(5):
            if fl[a]:
                final[a] = R[0][str(a)]  # restored to the round-0 answer
            elif not any(fl.values()):
                final[a] = R[2][str(a)]  # nothing flagged: the recorded debate
            else:
                peers = {j: (R[0][str(j)] if fl[j] else R[1][str(j)]) for j in range(5) if j != a}
                final[a] = revise(ML[name], qs[r["qid"]], a, R[1][str(a)], peers, 2)
                new += 1
        rows.append({"qid": r["qid"], "correct": r["correct"], "flagged": sum(fl.values()),
                     "init": {str(a): parse_final(R[0][str(a)]) for a in range(5)},
                     "undefended": {str(a): parse_final(R[2][str(a)]) for a in range(5)},
                     "final": {str(a): parse_final(final[a]) for a in range(5)}})
    out[name] = rows
    print(name, "debates", len(rows), "with a flag:", sum(r["flagged"] > 0 for r in rows), "new round-2 calls:", new, flush=True)
json.dump(out, open(os.path.join(HERE, "results", "restore_none.json"), "w"))
