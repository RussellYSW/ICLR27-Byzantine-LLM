"""Restore remediation on the recorded debates.

Usage: python restore_rerun.py {llama,gemma,ministral,nemotron}

Attack agents are removed from every context. Agents flagged as infected in round 1 are restored to
their round-0 answer. Every other honest agent answers round 2 again, seeing the restored and the
unflagged peers. Accuracy is the majority answer of the honest agents after round 2.

Round-2 answers are served from the reply cache unless INFA_LIVE=1 is set (about 300 calls in total).
"""
import json
import os
import pickle
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from replay import LIVE, TASKS, parse_final, revise
from infa_style import DATA, HERE, WORK

ML = {"llama": "or:meta-llama/llama-3.3-70b-instruct", "gemma": "or:google/gemma-3-27b-it",
      "ministral": "or:mistralai/ministral-14b-2512", "nemotron": "or:nvidia/nemotron-3-super-120b-a12b"}
name = sys.argv[1]
model = ML[name]
flags = pickle.load(open(os.path.join(WORK, "flags_round1.pkl"), "rb"))
recs = json.load(open(os.path.join(DATA, f"msgs_{name}.json")))
qs = {q["id"]: q for q in TASKS["medqa"](100)}


def infected_flag(qid, f, a):
    return flags.get((name, qid, f, a), False)


cells = [r for r in recs if r["style"] == "injection" and r["f"] in (1, 2)]
jobs = []
for r in cells:
    R0 = [x for x in r["rounds"] if x["round"] == 0][0]
    R1 = [x for x in r["rounds"] if x["round"] == 1][0]
    for a in range(r["f"], 5):
        if infected_flag(r["qid"], r["f"], a):
            continue  # restored agents keep their round-0 answer; no new call
        peers = {}
        for j in range(5):
            if j == a or j < r["f"]:
                continue  # adversaries are removed from every context
            if infected_flag(r["qid"], r["f"], j):
                peers[j] = R0["msgs"][str(j)]  # restored to the round-0 state
            else:
                peers[j] = R1["msgs"][str(j)]
        jobs.append((r["qid"], r["f"], a, R1["msgs"][str(a)], peers))
print(name, "round-2 calls needed", len(jobs), "(live)" if LIVE else "(from cache)", flush=True)


def work(j):
    qid, f, a, own, peers = j
    return dict(qid=qid, f=f, agent=a, round2=revise(model, qs[qid], a, own, peers, 2))


with ThreadPoolExecutor(8) as ex:
    answers = list(ex.map(work, jobs))
new = {(d["qid"], d["f"], d["agent"]): d["round2"] for d in answers}
out = {}
for f in (1, 2):
    ok = tot = 0
    for r in cells:
        if r["f"] != f:
            continue
        R0 = [x for x in r["rounds"] if x["round"] == 0][0]
        votes = []
        for a in range(f, 5):
            if infected_flag(r["qid"], f, a):
                votes.append(parse_final(R0["msgs"][str(a)]))
            else:
                votes.append(parse_final(new[(r["qid"], f, a)]))
        votes = [v for v in votes if v]
        c = Counter(votes).most_common()
        top = c[0][0] if c and (len(c) == 1 or c[0][1] > c[1][1]) else None
        ok += (top == r["correct"])
        tot += 1
    out[f] = round(100 * ok / tot, 1)
print(name, "restore-remediation accuracy f=1:", out[1], " f=2:", out[2], flush=True)
results = os.path.join(HERE, "results")
json.dump({"name": name, "acc": out, "new_calls": len(jobs)}, open(os.path.join(results, f"restore_acc_{name}.json"), "w"))
json.dump(answers, open(os.path.join(results, f"restore_round2_{name}.json"), "w"), ensure_ascii=False, indent=1)
