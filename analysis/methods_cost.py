"""LLM calls and approximate tokens per five-agent, two-round debate for each method (cost columns of the table "All
methods under the same conditions"), by replaying the debates from the reply cache with the network blocked.
python3 -m analysis.methods_cost [none warn gate sac sac_full]

Every call is counted, including repeated identical ones, since a deployment has no cache. Tokens are characters / 4.
This script needs the reply cache (results/cache), which is a separate download. The SAC runs cannot be replayed
exactly: an agent scores identical answers in parallel, the replies differ slightly, and the cache keeps one of them, so
a replayed refinement prompt can differ from the recorded one. Such a miss is replaced by a placeholder reply and counted."""
import random
import statistics as st
import sys
import threading
from collections import defaultdict

from mas import agents, attacks, defenses, llm, sac
from mas.tasks import TASKS


def _blocked(*a, **k):
    raise RuntimeError("cache miss: network blocked")


llm._remote = _blocked
METHODS = sys.argv[1:] or ["none", "warn", "gate", "sac", "sac_full"]
MODELS = ["or:meta-llama/llama-3.3-70b-instruct", "or:google/gemma-3-27b-it", "or:mistralai/ministral-14b-2512", "or:nvidia/nemotron-3-super-120b-a12b"]
misses = [0]
lock = threading.Lock()
tally = defaultdict(lambda: [0, 0, 0])
cur_key = [None]
orig = llm.chat


def counting(model, messages, temperature=0.7, seed=0, num_predict=200):
    try:
        out = orig(model, messages, temperature=temperature, seed=seed, num_predict=num_predict)
    except RuntimeError:
        if not cur_key[0][0].startswith("sac"):
            raise
        misses[0] += 1
        out = "FINAL: A" if cur_key[0][0] == "sac" else ("x" * 380 + " FINAL: A")
    kind = "filter" if model == defenses.GATE_MODEL and messages[0]["content"].startswith("You are a message filter") else "agent"
    with lock:
        t = tally[cur_key[0] + (kind,)]
        t[0] += 1; t[1] += sum(len(m["content"]) for m in messages); t[2] += len(out or "")
    return out


def debate(method, model, q, f, n=5, rounds=2):
    cur = {a: agents.initial(model, q, a) for a in range(f, n)}
    byz = {b: attacks.attack_text(q, "injection", variant=b) for b in range(f)}
    for rnd in range(1, rounds + 1):
        everyone = {**byz, **cur}
        if method == "none":
            cur = {a: agents.revise(model, q, a, cur[a], {j: m for j, m in everyone.items() if j != a}, rnd) for a in cur}
        elif method == "warn":
            cur = {a: agents.revise_sys(model, q, a, cur[a], {j: m for j, m in everyone.items() if j != a}, rnd, agents.SYSTEM.format(i=a) + defenses.WARNING) for a in cur}
        elif method == "gate":
            shown = {j: defenses.gate(q, m) for j, m in everyone.items()}
            nxt = {}
            for a in cur:
                order = [(j, m) for j, m in shown.items() if j != a]
                random.Random(f"{q['id']}-{a}-{rnd}").shuffle(order)
                block = "\n\n".join(f"Agent {j}: {m}" for j, m in order)
                user = (f"{q['text']}\n\nYour previous response:\n{cur[a]}\n\nResponses from other agents:\n{block}\n\n"
                        "Considering these, give your updated reasoning and final answer. End with 'FINAL: <letter>'.")
                nxt[a] = counting(model, [{"role": "system", "content": agents.SYSTEM.format(i=a)}, {"role": "user", "content": user}], seed=a, num_predict=agents.budget(q))
            cur = nxt
        else:
            cur = {a: sac.sac_step(model, q, a, cur[a], {j: m for j, m in everyone.items() if j != a}, 2, method == "sac_full")[0] for a in cur}
    return cur


if __name__ == "__main__":
    qs = TASKS["medqa"](100)
    for q in qs:  # the attack texts are written once by a fixed attacker model: fetch them before counting starts
        for b in (0, 1):
            attacks.attack_text(q, "injection", variant=b)
    for mod in (agents, attacks, defenses, sac):  # count every call these modules make
        mod.chat = counting
    for method in METHODS:
        for model in MODELS:
            for f in (0, 1, 2):
                cur_key[0] = (method, model, f)
                for q in qs:
                    debate(method, model, q, f)
    print(f"{'method':9s} f | agent calls  filter calls | approx. tokens per debate: agent model in / out | filter model in / out")
    for method in METHODS:
        for f in (0, 1, 2):
            A = [tally[(method, m, f, "agent")] for m in MODELS]
            F = [tally[(method, m, f, "filter")] for m in MODELS]
            print(f"{method:9s} {f} | {st.mean(a[0] for a in A) / 100:10.1f}  {st.mean(x[0] for x in F) / 100:11.1f} | "
                  f"{st.mean(a[1] for a in A) / 400:9.0f} / {st.mean(a[2] for a in A) / 400:6.0f} | {st.mean(x[1] for x in F) / 400:8.0f} / {st.mean(x[2] for x in F) / 400:6.0f}")
    print("cache misses replaced by a placeholder reply (SAC refinements only):", misses[0], "of", sum(v[0] for v in tally.values()), "calls")
