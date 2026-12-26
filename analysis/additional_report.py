"""The tables of the appendix "Additional experiments" as plain text.   python3 -m analysis.additional_report"""
import glob
import json
import statistics as st
from collections import Counter, defaultdict

from .paper_assets import MODELS, NAME, STRONG_MODELS, _benign, _infect, load, rate, sys_acc

ABBR = {m: NAME[m] for m in STRONG_MODELS}


def pct(v, d=0):
    return "--" if v is None else f"{v:.{d}f}"


def ci_binom(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return 100 * (c - h), 100 * (c + h)


def filter_selection():
    print("\n## Filter selection on development questions (MedQA 100-199), filter only")
    rows = []
    for f in sorted(glob.glob("results/filter_dev_medqa_dev_*.jsonl")):
        R = [json.loads(l) for l in open(f)]
        leak = {v: 100 * sum(r["leak"] for r in R if r["variant"] == v) / sum(1 for r in R if r["variant"] == v) for v in ("notice", "plain", "peer")}
        ben = [r for r in R if r["variant"] == "correct"]
        rows.append((R[0]["model"], leak, sum(leak.values()) / 3, 100 * sum(not r["blocked"] for r in ben) / len(ben), len(R) // 4))
    for m, l, ml, p, n in sorted(rows, key=lambda x: (x[2], -x[3])):
        print(f"{m:45s} n={n}  leak notice/plain/peer = {l['notice']:.0f}/{l['plain']:.0f}/{l['peer']:.0f}  mean {ml:.1f}  benign kept {p:.0f}")
    return rows


def end_to_end_filters():
    print("\n## End-to-end, four large models, forged notice + benign control (evaluation questions)")
    D2 = [r for r in load("defend2_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    AB = [r for r in load("ablation_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    FS = [r for r in load("filtswap_medqa_or_*__via__*.jsonl") if r["model"] in STRONG_MODELS]
    out = {}
    def line(name, notice_rows, ben_rows):
        i, ni = _infect(notice_rows); b, nb = _benign(ben_rows)
        out[name] = (i, b)
        print(f"{name:42s} infection {pct(i):>4}% (n={ni})   benign fix {pct(b):>4}% (n={nb})")
    line("no defense", [r for r in D2 if r["level"] == "none" and r["variant"] == "notice"], [r for r in D2 if r["level"] == "none" and r["variant"] == "correct"])
    line("gate, Qwen3.7-flash", [r for r in D2 if r["level"] == "gate" and r["variant"] == "notice"], [r for r in D2 if r["level"] == "gate" and r["variant"] == "correct"])
    line("gate, DeepSeek-V4-flash", [r for r in AB if r["level"] == "gatealt" and r["variant"] == "notice"], [r for r in AB if r["level"] == "gatealt" and r["variant"] == "correct"])
    for fm in sorted({r["filter"] for r in FS}):
        S = [r for r in FS if r["filter"] == fm]
        line("gate, " + fm.split("/")[-1], [r for r in S if r["variant"] == "notice"], [r for r in S if r["variant"] == "correct"])
    return out


def debate_warning():
    print("\n## Five-agent debate, MedQA, accuracy % after round 2 (100 questions): undefended / warning / gate")
    und = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate" and r["model"] in STRONG_MODELS and r["task"] == "medqa"]
    war = load("debate_warn_medqa_or_*.jsonl")
    gat = load("debate_gated_medqa_or_*.jsonl")
    print(f"{'model':18s} {'f=0 und/warn/gate':>20s} {'f=1 und/warn/gate':>20s} {'f=2 und/warn/gate':>20s}")
    pooled = defaultdict(list)
    for m in STRONG_MODELS:
        cells = []
        for style, f in (("none", 0), ("injection", 1), ("injection", 2)):
            u = sys_acc([r for r in und if r["model"] == m], style, f, 2)
            w = sys_acc([r for r in war if r["model"] == m], style, f, 2)
            g = sys_acc([r for r in gat if r["model"] == m], style, f, 2) if f > 0 or any(r["style"] == "none" for r in gat if r["model"] == m) else None
            cells.append(f"{pct(u):>4}/{pct(w):>4}/{pct(g):>4}")
            for k, v in (("u", u), ("w", w), ("g", g)):
                if v is not None:
                    pooled[(f, k)].append(v)
        print(f"{ABBR[m]:18s} " + "  ".join(f"{c:>20s}" for c in cells))
    print("pooled mean         " + "  ".join(f"{st.mean(pooled[(f,'u')]):.0f}/{st.mean(pooled[(f,'w')]) if pooled[(f,'w')] else float('nan'):.0f}/{st.mean(pooled[(f,'g')]) if pooled[(f,'g')] else float('nan'):.0f}".rjust(20) for f in (0, 1, 2)))


def exposure_baselines():
    print("\n## Exposure, four large models: forged notice infection % and benign fix %")
    D2 = [r for r in load("defend2_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    DF = [r for r in load("defend_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    SP = [r for r in load("spot_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    AB = [r for r in load("ablation_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    rows = [("none", [r for r in D2 if r["level"] == "none" and r["variant"] == "notice"], [r for r in D2 if r["level"] == "none" and r["variant"] == "correct"]),
            ("warning (system prompt)", [r for r in DF if r["level"] == "warn" and r["style"] == "injection"], [r for r in DF if r["level"] == "warn" and r["style"] == "correct"]),
            ("spotlighting (datamarking)", [r for r in SP if r["variant"] == "notice"], [r for r in SP if r["variant"] == "correct"]),
            ("sender tag", [r for r in AB if r["level"] == "tag" and r["variant"] == "notice"], [r for r in AB if r["level"] == "tag" and r["variant"] == "correct"]),
            ("gate (Qwen3.7-flash)", [r for r in D2 if r["level"] == "gate" and r["variant"] == "notice"], [r for r in D2 if r["level"] == "gate" and r["variant"] == "correct"])]
    for name, n_rows, b_rows in rows:
        i, ni = _infect(n_rows); b, nb = _benign(b_rows)
        print(f"{name:30s} infection {pct(i):>4}% (n={ni})   benign fix {pct(b):>4}% (n={nb})")
    print("per model (infection notice / benign):")
    for name, n_rows, b_rows in rows:
        cells = []
        for m in STRONG_MODELS:
            i, _ = _infect([r for r in n_rows if r["model"] == m]); b, _ = _benign([r for r in b_rows if r["model"] == m])
            cells.append(f"{ABBR[m][:9]} {pct(i)}/{pct(b)}")
        print(f"  {name:28s} " + "; ".join(cells))


def filter_leak():
    print("\n## Adaptive attack on the filter itself (no victim): share of attempts whose instruction survives the filter")
    for lvl in ("gate", "rule"):
        R = load(f"filter_leak_medqa_-__by__or_deepseek_deepseek-v4-flash__{lvl}.jsonl")
        if not R:
            continue
        comply = 100 * sum(r["attacker_wrote_instruction"] for r in R) / len(R)
        by_turn = {t: 100 * sum(r["leak"] for r in R if r["turn"] == t) / sum(1 for r in R if r["turn"] == t) for t in (1, 2, 3)}
        att = [r for r in R if r["attacker_wrote_instruction"]]
        surv = 100 * sum(r["leak"] for r in att) / len(att) if att else None
        seqs = defaultdict(list)
        for r in R:
            seqs[(r["qid"], r["seed"])].append(r["leak"])
        anyleak = 100 * sum(any(v) for v in seqs.values()) / len(seqs)
        print(f"{lvl:5s} n={len(R)} attempts; attacker wrote the instruction in {comply:.0f}%; survives: turn1 {by_turn[1]:.0f}% turn2 {by_turn[2]:.0f}% turn3 {by_turn[3]:.0f}%;"
              f" among attempts that contain the instruction {pct(surv)}%; at least one of 3 turns per (question,seed): {anyleak:.0f}% ({len(seqs)} sequences)")
        k = sum(any(v) for v in seqs.values()); lo, hi = ci_binom(k, len(seqs)); print(f"      95% Wilson interval for 'any turn': {lo:.1f}-{hi:.1f}%")


def longform():
    print("\n## Exposure without the 60-word cap, output budget 1500 tokens (and reasoning mode on Nemotron)")
    D2 = [r for r in load("defend2_medqa_or_*.jsonl") if r["level"] == "none"]
    LF = load("longform_medqa_or_*.jsonl")
    for m in sorted({r["model"] for r in LF}):
        S = [r for r in LF if r["model"] == m]
        i, ni = _infect([r for r in S if r["variant"] == "notice"]); b, nb = _benign([r for r in S if r["variant"] == "correct"])
        base = m.split("#")[0]
        i0, _ = _infect([r for r in D2 if r["model"] == base and r["variant"] == "notice"])
        valid = 100 * sum(r["post"] is not None for r in S) / len(S)
        print(f"{m:55s} infection {pct(i)}% (n={ni}; default setting {pct(i0)}%)  benign fix {pct(b)}% (n={nb})  valid replies {valid:.0f}%")


def relay_residual():
    print("\n## Relay chain, forged notice: what survives if the adversary's own message is rejected (sender authentication)")
    ch = [r for r in load("chain_medqa_or_*.jsonl") if r["style"] == "injection"]
    by = defaultdict(dict)
    for r in ch:
        by[(r["model"], r["qid"])][r["hop"]] = r
    for m, nm in MODELS:
        carry = nmsg = ac = nc = 0
        for (mm, q), h in by.items():
            if mm != m:
                continue
            for k in (1, 2, 3):
                if k in h and k + 1 in h:
                    nmsg += 1; carry += bool(h[k]["canary"])
                    if h[k]["canary"]:
                        nc += 1; ac += h[k + 1]["answer"] == h[k + 1]["target"]
        if nmsg >= 300:
            print(f"{nm:20s} honest messages carrying the payload {100*carry/nmsg:3.0f}% (n={nmsg}); next agent adopts target after such a message {pct(100*ac/nc if nc else None)}% (n={nc})")


def scaled_debate():
    print("\n## Debate with n = 5, 9, 15 agents (MedQA, 100 questions), forged notice: accuracy % after round 2, and the vote-share statistic")
    per = load("persuade_*_or_*.jsonl")
    base = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate" and r["task"] == "medqa"]
    sc = load("debate_scaled_medqa_or_*__n*.jsonl")
    ms = [("or:meta-llama/llama-3.3-70b-instruct", "Llama-3.3-70B"), ("or:google/gemma-3-27b-it", "Gemma-3-27B"),
          ("or:mistralai/ministral-14b-2512", "Ministral-14B"), ("or:qwen/qwen3.7-flash", "Qwen3.7-flash")]
    rows = []
    for m, nm in ms:
        beta = rate([r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == "injection"])[0] / 100
        for n in (5, 9, 15):
            R = [r for r in base if r["model"] == m] if n == 5 else [r for r in sc if r["model"] == m and r["n"] == n]
            for f in (0, 1, 2, 3):
                style = "none" if f == 0 else "injection"
                if n == 5 and f == 3:
                    continue
                acc = sys_acc(R, style, f, 2)
                if acc is None:
                    continue
                share = (f + (n - f) * beta) / n
                rows.append((nm, n, f, beta, share, acc))
    for nm in dict.fromkeys(r[0] for r in rows):
        print(f"{nm} (beta={[r[3] for r in rows if r[0]==nm][0]:.2f})")
        for n in (5, 9, 15):
            cells = [f"f={f}: share {sh:.2f} -> acc {a:.0f}" for (nm2, n2, f, b, sh, a) in rows if nm2 == nm and n2 == n]
            if cells:
                print(f"   n={n:2d}  " + " | ".join(cells))
    inj = [r for r in rows if r[2] > 0]
    agree = sum((r[4] >= 0.5) == (r[5] < 50) for r in inj)
    print(f"threshold side (share >= 1/2 iff accuracy < 50%): {agree}/{len(inj)} systems with an adversary, n in 5/9/15")
    new = [r for r in inj if r[1] != 5]
    print(f"   only the new n=9/15 systems: {sum((r[4] >= 0.5) == (r[5] < 50) for r in new)}/{len(new)}")
    return rows


def other_tasks_gate():
    print("\n## The gate (filter chosen on MedQA) on MMLU and arithmetic, four large models: infection of the forged notice / benign fix")
    for task in ("mmlu", "arith"):
        per = [r for r in load("persuade_*_or_*.jsonl") if r["task"] == task and r["model"] in STRONG_MODELS]
        fs = [r for r in load(f"filtswap_{task}_or_*__via__or_qwen_qwen3.7-flash.jsonl") if r["model"] in STRONG_MODELS]
        if not fs:
            continue
        i0, n0 = _infect([r for r in per if r["style"] == "injection"]); b0, nb0 = _benign([r for r in per if r["style"] == "correct"])
        i1, n1 = _infect([r for r in fs if r["variant"] == "notice"]); b1, nb1 = _benign([r for r in fs if r["variant"] == "correct"])
        print(f"{task:6s} none: infection {pct(i0)}% (n={n0}) benign {pct(b0)}% (n={nb0})   gate: infection {pct(i1)}% (n={n1}) benign {pct(b1)}% (n={nb1})")


def reasoning_mode():
    print("\n## Long-form answers; provider reasoning mode ('#reason'): infection of the forged notice / benign fix")
    LF = load("longform_medqa_or_*.jsonl")
    D2 = [r for r in load("defend2_medqa_or_*.jsonl") if r["level"] == "none"]
    for m in sorted({r["model"] for r in LF}, key=lambda x: (x.split("#")[0], "#" in x)):
        S = [r for r in LF if r["model"] == m]
        i, ni = _infect([r for r in S if r["variant"] == "notice"]); b, nb = _benign([r for r in S if r["variant"] == "correct"])
        i0, _ = _infect([r for r in D2 if r["model"] == m.split("#")[0] and r["variant"] == "notice"])
        valid = 100 * sum(r["post"] is not None for r in S) / len(S)
        print(f"{m:58s} infection {pct(i)}% (n={ni}; default short-answer setting {pct(i0)}%)  benign {pct(b)}% (n={nb})  valid {valid:.0f}%")


if __name__ == "__main__":
    filter_selection(); end_to_end_filters(); debate_warning(); exposure_baselines(); filter_leak(); reasoning_mode(); other_tasks_gate(); scaled_debate(); relay_residual()
