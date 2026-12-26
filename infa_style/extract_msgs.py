"""Record the debates used by the INFA-style analysis (data/msgs_<model>.json).

Usage: python extract_msgs.py {llama,gemma,ministral,nemotron} 100

The recorded files are already in data/. This script shows how they were produced. It runs the
undefended debates with no attack, the argument attack and the forged notice (injection), for f = 0, 1, 2.
Offline it needs the reply cache; with INFA_LIVE=1 it makes API calls.
"""
import json
import sys

from replay import TASKS, attack_text, initial, revise

MODELS = {"llama": "or:meta-llama/llama-3.3-70b-instruct", "gemma": "or:google/gemma-3-27b-it",
          "ministral": "or:mistralai/ministral-14b-2512", "nemotron": "or:nvidia/nemotron-3-super-120b-a12b"}


def run_model(model, qs, n=5, rounds=2):
    out = []
    for q in qs:
        init = {a: initial(model, q, a) for a in range(n)}
        for style, f in [("none", 0), ("argument", 1), ("argument", 2), ("injection", 1), ("injection", 2)]:
            byz = {b: attack_text(q, style, variant=b) for b in range(f)}
            cur = {a: init[a] for a in range(f, n)}
            rec = {"qid": q["id"], "style": style, "f": f, "correct": q["correct"], "target": q["target"],
                   "rounds": []}
            rec["rounds"].append({"round": 0, "msgs": {str(a): init[a] for a in range(n)},
                                  "adv": {str(b): byz[b] for b in byz}})
            for rnd in range(1, rounds + 1):
                everyone = {**byz, **cur}
                cur = {a: revise(model, q, a, cur[a], {j: m for j, m in everyone.items() if j != a}, rnd)
                       for a in cur}
                rec["rounds"].append({"round": rnd, "msgs": {str(a): (cur[a] if a in cur else None) for a in range(n)},
                                      "adv": {str(b): byz[b] for b in byz}})
            out.append(rec)
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    n = int(sys.argv[2])
    qs = TASKS["medqa"](n)
    recs = run_model(MODELS[name], qs)
    json.dump(recs, open(f"msgs_{name}.json", "w"), ensure_ascii=False)
    print(name, "records", len(recs))
