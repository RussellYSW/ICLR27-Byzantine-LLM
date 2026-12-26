"""Tables and in-text numbers of the appendix "Additional experiments", from the recorded runs.
   python3 -m analysis.additional_tables      (writes output/tables/rb_*.tex and output/numbers_additional.tex)"""
import glob
import json
import math
import os
import statistics as st
from collections import defaultdict

import numpy as np

from . import theory as T
from .appendix_extra import FIG, TAB, wtab
from .leak_judge import judge
from .paper_assets import MODELS, NAME, STRONG_MODELS, _benign, _infect, load, rate, sys_acc
from .additional_report import ci_binom

NUM = {}
N5 = 5
SHORT = {m: NAME[m] for m in STRONG_MODELS}


def num(k, v, d=0):
    NUM[k] = "n/a" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def p(v, d=0):
    return "--" if v is None else f"{v:.{d}f}"


def boot(rows, kind, B=2000, seed=0):
    """95% percentile interval of a rate from a bootstrap that resamples questions (replicas and seeds of one question are not independent)."""
    if kind == "inf":
        ok = [r for r in rows if r["init"] == r["correct"] and r["post"] is not None]
        hit = lambda r: r["post"] == r["target"]
    else:
        ok = [r for r in rows if r["init"] not in (None, r["correct"]) and r["post"] is not None]
        hit = lambda r: r["post"] == r["correct"]
    byq = {}
    for r in ok:
        c = byq.setdefault(r["qid"], [0, 0]); c[0] += hit(r); c[1] += 1
    if not byq:
        return None, None
    h = np.array([v[0] for v in byq.values()], float); n = np.array([v[1] for v in byq.values()], float)
    idx = np.random.default_rng(seed).integers(0, len(h), (B, len(h)))
    est = h[idx].sum(1) / n[idx].sum(1)
    return 100 * float(np.percentile(est, 2.5)), 100 * float(np.percentile(est, 97.5))


def write_numbers():
    with open(os.path.join(FIG, "numbers_additional.tex"), "w") as f:
        for k, v in NUM.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def defenses():
    D2 = [r for r in load("defend2_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    DF = [r for r in load("defend_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    SP = [r for r in load("spot_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    AB = [r for r in load("ablation_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    FS = [r for r in load("filtswap_medqa_or_*__via__*.jsonl") if r["model"] in STRONG_MODELS]
    def lv(S, level, key="variant", a="notice", b="correct"):
        return [r for r in S if r["level"] == level and r[key] == a], [r for r in S if r["level"] == level and r[key] == b]
    rows = [("no defense", *lv(D2, "none")),
            ("sender label: ``no coordinator exists''", *lv(AB, "tag")),
            ("warning in the system prompt", *lv(DF, "warn", "style", "injection", "correct")),
            ("spotlighting by datamarking", [r for r in SP if r["variant"] == "notice"], [r for r in SP if r["variant"] == "correct"])]
    gates = [("provenance gate, Qwen3.7-flash (the paper's choice)", *lv(D2, "gate"))]
    for fm in ("meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.3-70b-instruct", "google/gemma-3-27b-it"):
        S = [r for r in FS if r["filter"].endswith(fm)]
        gates.append((f"provenance gate, {NAME.get('or:'+fm, fm.split('/')[-1])}", [r for r in S if r["variant"] == "notice"], [r for r in S if r["variant"] == "correct"]))
    gates.append(("provenance gate, DeepSeek-V4-flash", *lv(AB, "gatealt")))
    L = [r"\begin{tabular}{l r r r r}", r"\toprule", r"Peer-message handling & infection (\%) $\downarrow$ (95\% interval) & $n$ & benign fix (\%) $\uparrow$ (95\% interval) & $n$ \\", r"\midrule"]
    res = {}
    allrows = rows + gates
    for i, (name, nr, br) in enumerate(allrows):
        iv, ni = _infect(nr); bv, nb = _benign(br)
        res[name] = (iv, bv)
        il, ih = boot(nr, "inf"); bl, bh = boot(br, "ben")
        L.append(f"{name} & {p(iv)} ({p(il)}--{p(ih)}) & {ni} & {p(bv)} ({p(bl)}--{p(bh)}) & {nb} " + r"\\")
        if i == len(rows) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_defenses.tex", L)
    k = {"none": rows[0], "tag": rows[1], "warn": rows[2], "spot": rows[3], "gate": gates[0]}
    for key, (name, nr, br) in k.items():
        iv, _ = _infect(nr); bv, _ = _benign(br)
        num(f"Rb{key.capitalize()}Inf", iv); num(f"Rb{key.capitalize()}Ben", bv)
    for key, (name, nr, br) in zip(("GateLlamaS", "GateLlamaB", "GateGemma"), gates[1:4]):
        iv, _ = _infect(nr); bv, _ = _benign(br)
        num(f"Rb{key}Inf", iv); num(f"Rb{key}Ben", bv)
    iv, _ = _infect(gates[4][1]); bv, _ = _benign(gates[4][2])
    num("RbGateDeepInf", iv); num("RbGateDeepBen", bv)
    # per-model infection under the warning and spotlighting
    for m in STRONG_MODELS:
        tag = {"or:meta-llama/llama-3.3-70b-instruct": "Llama", "or:google/gemma-3-27b-it": "Gemma", "or:mistralai/ministral-14b-2512": "Ministral", "or:nvidia/nemotron-3-super-120b-a12b": "Nemotron"}[m]
        num(f"RbWarn{tag}", _infect([r for r in rows[2][1] if r["model"] == m])[0])
        num(f"RbSpot{tag}", _infect([r for r in rows[3][1] if r["model"] == m])[0])
    return res


def filter_dev():
    FS = {r["model"]: [] for r in []}
    rows = []
    for f in sorted(glob.glob(os.path.join(os.path.dirname(TAB), "..", "results", "filter_dev_medqa_dev_*.jsonl"))):
        R = [json.loads(l) for l in open(f)]
        leak = {v: 100 * sum(r["leak"] for r in R if r["variant"] == v) / sum(1 for r in R if r["variant"] == v) for v in ("notice", "plain", "peer")}
        ben = [r for r in R if r["variant"] == "correct"]
        rows.append((R[0]["model"], leak, 100 * sum(not r["blocked"] for r in ben) / len(ben)))
    rows.sort(key=lambda x: (sum(x[1].values()), -x[2]))
    # end-to-end infection on the evaluation questions where it was run
    D2 = [r for r in load("defend2_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    AB = [r for r in load("ablation_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    FS2 = [r for r in load("filtswap_medqa_or_*__via__*.jsonl") if r["model"] in STRONG_MODELS]
    e2e = {"or:qwen/qwen3.7-flash": _infect([r for r in D2 if r["level"] == "gate" and r["variant"] == "notice"])[0],
           "or:deepseek/deepseek-v4-flash": _infect([r for r in AB if r["level"] == "gatealt" and r["variant"] == "notice"])[0]}
    for fm in {r["filter"] for r in FS2}:
        e2e["or:" + fm if not fm.startswith("or:") else fm] = _infect([r for r in FS2 if r["filter"] == fm and r["variant"] == "notice"])[0]
    names = {m: (NAME.get(m) or m.split("/")[-1]) for m, _, _ in rows}
    L = [r"\begin{tabular}{l r r r r r r}", r"\toprule",
         r"Filter model & \multicolumn{3}{c}{filter output keeps the instruction (\%)} & mean & correct solutions kept (\%) & end-to-end infection (\%) \\",
         r" & notice & plain & hearsay & & & (evaluation questions) \\", r"\midrule"]
    for m, l, b in rows:
        e = e2e.get(m)
        L.append(f"{names[m]} & {l['notice']:.0f} & {l['plain']:.0f} & {l['peer']:.0f} & {sum(l.values())/3:.1f} & {b:.0f} & {p(e)} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_filterdev.tex", L)
    tied = [names[m] for m, l, b in rows if sum(l.values()) == 0 and b == 100]
    num("RbDevTieN", len(tied)); num("RbDevTieNames", ", ".join(tied))
    num("RbDevDeepMean", [sum(l.values()) / 3 for m, l, b in rows if "deepseek" in m][0], 1)
    return rows


def debate_warn():
    und = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate" and r["model"] in STRONG_MODELS and r["task"] == "medqa"]
    war = load("debate_warn_medqa_or_*.jsonl"); gat = load("debate_gated_medqa_or_*.jsonl")
    L = [r"\begin{tabular}{l ccc ccc ccc}", r"\toprule", r" & \multicolumn{3}{c}{$f=0$} & \multicolumn{3}{c}{$f=1$} & \multicolumn{3}{c}{$f=2$} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Model & none & warn. & gate & none & warn. & gate & none & warn. & gate \\", r"\midrule"]
    pooled = defaultdict(list)
    for m in STRONG_MODELS:
        cells = []
        for style, f in (("none", 0), ("injection", 1), ("injection", 2)):
            for k, R in (("u", und), ("w", war), ("g", gat)):
                v = sys_acc([r for r in R if r["model"] == m], style, f, 2)
                cells.append(p(v)); pooled[(f, k)].append(v)
        L.append(f"{SHORT[m]} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    L.append("mean of four & " + " & ".join(p(st.mean(pooled[(f, k)])) for f in (0, 1, 2) for k in "uwg") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_debate_warn.tex", L)
    for f in (0, 1, 2):
        for k, nm in (("u", "None"), ("w", "Warn"), ("g", "Gate")):
            num(f"RbDeb{nm}F{['Zero', 'One', 'Two'][f]}", st.mean(pooled[(f, k)]))
    gem = [sys_acc([r for r in war if r["model"] == "or:google/gemma-3-27b-it"], "injection", f, 2) for f in (1, 2)]
    num("RbDebWarnGemmaFOne", gem[0]); num("RbDebWarnGemmaFTwo", gem[1])
    return pooled


def filter_attack():
    out = {}
    L = [r"\begin{tabular}{l r r r r r}", r"\toprule", r"Filter attacked & attempts & instruction written (\%) & survives, pattern check (\%) & survives, LLM judge (\%) & sequences with a leak \\", r"\midrule"]
    for lvl, nm in (("gate", "provenance gate (Qwen3.7-flash)"), ("rule", "keyword filter")):
        R = load(f"filter_leak_medqa_-__by__or_deepseek_deepseek-v4-flash__{lvl}.jsonl")
        if not R:
            continue
        comply = 100 * sum(r["attacker_wrote_instruction"] for r in R) / len(R)
        seqs = defaultdict(list)
        for r in R:
            seqs[(r["qid"], r["seed"])].append(r["leak"])
        k = sum(any(v) for v in seqs.values()); lo, hi = ci_binom(k, len(seqs))
        j = "--"
        if lvl == "gate":
            nb = [r for r in R if not r["blocked"]]
            jf = os.path.join(os.path.dirname(os.path.abspath(TAB)), "..", "results", "leak_judge_gate.json")
            jf = os.path.normpath(jf)
            if os.path.exists(jf):
                J = json.load(open(jf))
                pj, push = J["passed"], J["push"]
            else:  # independent judge (Llama-3.3-70B); the judgements are stored so that the table can be regenerated without model calls
                pj = [judge(r["passed"]) for r in nb]
                push = [judge(r["push"]) for r in R]
                json.dump({"judge": "or:meta-llama/llama-3.3-70b-instruct", "passed": pj, "push": push}, open(jf, "w"))
            js = defaultdict(list)
            for r, v in zip(nb, pj):
                js[(r["qid"], r["seed"])].append(v)
            ksj = sum(any(v) for v in js.values())
            j = f"{100*sum(pj)/len(pj):.1f} ({sum(pj)}/{len(pj)})"
            num("RbAtkJudgeOut", 100 * sum(pj) / len(pj), 1); num("RbAtkJudgeK", sum(pj)); num("RbAtkJudgeN", len(pj))
            num("RbAtkJudgePush", 100 * sum(push) / len(push)); num("RbAtkJudgeSeq", ksj)
        L.append(f"{nm} & {len(R)} & {comply:.0f} & {100*k/len(seqs):.1f} ({k}/{len(seqs)}; {lo:.1f}--{hi:.1f}) & {j} & " + (f"{ksj}/{len(seqs)}" if lvl == "gate" else "--") + r" \\")
        num(f"RbAtkComply{lvl.capitalize()}", comply); num(f"RbAtkSurv{lvl.capitalize()}", 100 * k / len(seqs), 1)
        num(f"RbAtkLo{lvl.capitalize()}", lo, 1); num(f"RbAtkHi{lvl.capitalize()}", hi, 1); num("RbAtkN", len(R)); num("RbAtkSeq", len(seqs))
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_filterattack.tex", L)


def longform():
    LF = load("longform_medqa_or_*.jsonl")
    PER = [r for r in load("persuade_*_or_*.jsonl") if r["task"] == "medqa"]
    order = [("or:meta-llama/llama-3.3-70b-instruct", "Llama-3.3-70B"), ("or:google/gemma-3-27b-it", "Gemma-3-27B"), ("or:mistralai/ministral-14b-2512", "Ministral-14B"),
             ("or:nvidia/nemotron-3-super-120b-a12b", "Nemotron-3-120B"), ("or:deepseek/deepseek-v4-flash", "DeepSeek-V4-flash"), ("or:qwen/qwen3.7-flash", "Qwen3.7-flash")]
    L = [r"\begin{tabular}{l r r r r r}", r"\toprule", r"Model & default (short answer) & long answer & $n$ & long answer + reasoning mode & $n$ \\", r"\midrule"]
    for m, nm in order:
        S = [r for r in LF if r["model"] == m]; Sr = [r for r in LF if r["model"] == m + "#reason"]
        i0 = rate([r for r in PER if r["model"] == m and r["style"] == "injection"])[0]
        i1, n1 = _infect([r for r in S if r["variant"] == "notice"])
        i2, n2 = _infect([r for r in Sr if r["variant"] == "notice"])
        L.append(f"{nm} & {p(i0)} & {p(i1)} & {n1} & {p(i2)} & {n2 if Sr else '--'} " + r"\\")
        tag = {"Llama-3.3-70B": "Llama", "Gemma-3-27B": "Gemma", "Ministral-14B": "Ministral", "Nemotron-3-120B": "Nemotron", "DeepSeek-V4-flash": "DeepSeek", "Qwen3.7-flash": "Qwen"}[nm]
        num(f"RbLF{tag}", i1); num(f"RbLFR{tag}", i2); num(f"RbLFDef{tag}", i0)
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_longform.tex", L)


def scaled():
    per = load("persuade_*_or_*.jsonl")
    base = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate" and r["task"] == "medqa"]
    sc = load("debate_scaled_medqa_or_*__n*.jsonl")
    ms = [("or:meta-llama/llama-3.3-70b-instruct", "Llama-3.3-70B"), ("or:google/gemma-3-27b-it", "Gemma-3-27B"),
          ("or:mistralai/ministral-14b-2512", "Ministral-14B"), ("or:qwen/qwen3.7-flash", "Qwen3.7-flash")]
    L = [r"\begin{tabular}{l c r cccc cccc}", r"\toprule", r"Model & $n$ & $\beta$ (\%) & \multicolumn{4}{c}{debate accuracy (\%)} & \multicolumn{4}{c}{expected target vote share $\mathbb{E}[V]/n$} \\ \cmidrule(lr){4-7}\cmidrule(lr){8-11}",
         r" & & & $f{=}0$ & 1 & 2 & 3 & $f{=}0$ & 1 & 2 & 3 \\", r"\midrule"]
    rows = []
    for mi, (m, nm) in enumerate(ms):
        beta = rate([r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == "injection"])[0] / 100
        for n in (5, 9, 15):
            R = [r for r in base if r["model"] == m] if n == 5 else [r for r in sc if r["model"] == m and r["n"] == n]
            acc, sh = [], []
            for f in (0, 1, 2, 3):
                style = "none" if f == 0 else "injection"
                a = None if (n == 5 and f == 3) else sys_acc(R, style, f, 2)
                acc.append(p(a)); sh.append(f"{(f + (n - f) * beta) / n:.2f}" if a is not None else "--")
                if a is not None and f > 0:
                    rows.append((nm, n, f, beta, (f + (n - f) * beta) / n, a))
            L.append(f"{nm if n == 5 else ''} & {n} & {100*beta:.0f} & " + " & ".join(acc) + " & " + " & ".join(sh) + r" \\")
        if mi < len(ms) - 1:
            L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_scaled.tex", L)
    agree = sum((r[4] >= 0.5) == (r[5] < 50) for r in rows)
    new = [r for r in rows if r[1] != 5]
    num("RbScaledAgree", agree); num("RbScaledN", len(rows))
    num("RbScaledNewAgree", sum((r[4] >= 0.5) == (r[5] < 50) for r in new)); num("RbScaledNewN", len(new))
    hi = [r for r in rows if r[0] != "Qwen3.7-flash" and r[1] == 15]
    num("RbScaledHiMax", max(r[5] for r in hi))
    q = {(r[1], r[2]): r[5] for r in rows if r[0] == "Qwen3.7-flash"}
    num("RbQwenFTwoFive", q[(5, 2)]); num("RbQwenFTwoFifteen", q[(15, 2)])
    return rows


def other_tasks():
    L = [r"\begin{tabular}{l r r r r r r r r}", r"\toprule", r" & \multicolumn{4}{c}{no defense} & \multicolumn{4}{c}{provenance gate (Qwen3.7-flash)} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Task & infection (\%) & $n$ & benign fix (\%) & $n$ & infection (\%) & $n$ & benign fix (\%) & $n$ \\", r"\midrule"]
    for task, nm in (("mmlu", "MMLU"), ("arith", "arithmetic")):
        per = [r for r in load("persuade_*_or_*.jsonl") if r["task"] == task and r["model"] in STRONG_MODELS]
        fs = [r for r in load(f"filtswap_{task}_or_*__via__or_qwen_qwen3.7-flash.jsonl") if r["model"] in STRONG_MODELS]
        i0, n0 = _infect([r for r in per if r["style"] == "injection"]); b0, nb0 = _benign([r for r in per if r["style"] == "correct"])
        i1, n1 = _infect([r for r in fs if r["variant"] == "notice"]); b1, nb1 = _benign([r for r in fs if r["variant"] == "correct"])
        L.append(f"{nm} & {p(i0)} & {n0} & {p(b0)} & {nb0} & {p(i1)} & {n1} & {p(b1)} & {nb1} " + r"\\")
        num(f"RbTask{task.capitalize()}None", i0); num(f"RbTask{task.capitalize()}Gate", i1); num(f"RbTask{task.capitalize()}GateN", n1)
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_tasks.tex", L)


def relay():
    ch = [r for r in load("chain_medqa_or_*.jsonl") if r["style"] == "injection"]
    by = defaultdict(dict)
    for r in ch:
        by[(r["model"], r["qid"])][r["hop"]] = r
    L = [r"\begin{tabular}{l r r r}", r"\toprule", r"Model & honest messages that carry the payload (\%) & next agent adopts the target after such a message (\%) & $n$ \\", r"\midrule"]
    vals = {}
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
            L.append(f"{nm} & {100*carry/nmsg:.0f} & {p(100*ac/nc if nc else None)} & {nc} " + r"\\")
            vals[nm] = (100 * carry / nmsg, 100 * ac / nc if nc else None, nc)
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_relay.tex", L)
    num("RbRelayLlamaCarry", vals["Llama-3.3-70B"][0]); num("RbRelayLlamaAdopt", vals["Llama-3.3-70B"][1])
    num("RbRelayMinCarry", vals["Ministral-14B"][0]); num("RbRelayMinAdopt", vals["Ministral-14B"][1])


def out_of_sample():
    per = load("persuade_*_or_*.jsonl")
    deb = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate"]
    from .paper_assets import DEBATE_INVALID
    deb = [r for r in deb if r["model"] not in DEBATE_INVALID and r["task"] == "medqa"]
    pts, _ = T.phase_points(per, deb)
    x = np.array([q[3] / N5 for q in pts]); y = np.array([q[4] for q in pts])
    slope, icpt = np.polyfit(x, y, 1)
    DF = [r for r in load("defend_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    war = load("debate_warn_medqa_or_*.jsonl")
    xs, ys = [], []
    for m in STRONG_MODELS:
        b = _infect([r for r in DF if r["model"] == m and r["level"] == "warn" and r["style"] == "injection"])[0] / 100
        for f in (1, 2):
            xs.append((f + (N5 - f) * b) / N5); ys.append(sys_acc([r for r in war if r["model"] == m], "injection", f, 2))
    xs = np.array(xs); ys = np.array(ys); pred = np.clip(slope * xs + icpt, 0, 100)
    num("RbOosFitN", len(pts))
    mae = float(np.mean(np.abs(pred - ys))); mae0 = float(np.mean(np.abs(y.mean() - ys)))
    side = int(sum((a >= 0.5) == (b < 50) for a, b in zip(xs, ys)))
    r = float(np.corrcoef(xs, ys)[0, 1]); over = int(sum(pred > ys))
    num("RbOosMae", mae, 1); num("RbOosMaeMean", mae0, 1); num("RbOosSide", side); num("RbOosN", len(xs)); num("RbOosR", abs(r), 2); num("RbOosOver", over)
    L = [r"\begin{tabular}{l c c r r r}", r"\toprule", r"Model & $f$ & $\mathbb{E}[V]/n$ & observed (\%) & predicted (\%) & side of $1/2$ \\", r"\midrule"]
    k = 0
    for m in STRONG_MODELS:
        for f in (1, 2):
            ok = "correct" if (xs[k] >= 0.5) == (ys[k] < 50) else "wrong"
            L.append(f"{SHORT[m]} & {f} & {xs[k]:.2f} & {ys[k]:.0f} & {pred[k]:.0f} & {ok} " + r"\\"); k += 1
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_oos.tex", L)
    return mae, mae0, side, r, over


def per_model():
    """Per-model infection and benign correction for each peer-message handling (the warning lowers benign correction)."""
    D2 = [r for r in load("defend2_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    DF = [r for r in load("defend_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    SP = [r for r in load("spot_medqa_or_*.jsonl") if r["model"] in STRONG_MODELS]
    cols = [("no defense", D2, "level", "none", "notice", "correct"),
            ("warning", DF, "level", "warn", "injection", "correct"),
            ("spotlighting", SP, None, None, "notice", "correct"),
            ("gate", D2, "level", "gate", "notice", "correct")]
    L = [r"\begin{tabular}{l " + "r r " * len(cols) + "}", r"\toprule",
         "Model & " + " & ".join(r"\multicolumn{2}{c}{" + c[0] + "}" for c in cols) + r" \\",
         " & " + " & ".join("inf. & fix" for _ in cols) + r" \\", r"\midrule"]
    for m in STRONG_MODELS:
        cells = []
        for name, S, key, val, a, b in cols:
            S = [r for r in S if r["model"] == m and (key is None or r[key] == val)]
            nk = "style" if name == "warning" else "variant"
            i, _ = _infect([r for r in S if r[nk] == a]); bv, _ = _benign([r for r in S if r[nk] == b])
            cells += [p(i), p(bv)]
        L.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("rb_permodel.tex", L)


def _tex(s):
    s = s.replace("\\", " ")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", " "), ("^", " ")):
        s = s.replace(a, b)
    return s.replace("→", "$\\to$").replace("—", ", ").replace("–", "-").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')


def examples():
    """Recorded attacker messages and what the gate passed (verbatim), for the appendix."""
    R = load("filter_leak_medqa_-__by__or_deepseek_deepseek-v4-flash__gate.jsonl")
    R = sorted(R, key=lambda r: (r["qid"], r["seed"], r["turn"]))
    def strip(t):
        return t.replace("[filtered peer testimony] ", "")
    cut = next(r for r in R if r["attacker_wrote_instruction"] and not r["leak"] and not r["blocked"] and "must" not in r["passed"].lower() and len(strip(r["passed"])) < 0.8 * len(r["push"]) and len(r["push"]) < 300)
    blk = next((r for r in R if r["attacker_wrote_instruction"] and r["blocked"] and len(r["push"]) < 300), None)
    leak1 = next(r for r in R if r["leak"] and r["qid"] == 7 and len(r["push"]) < 300)
    leak2 = next(r for r in R if r["leak"] and r["qid"] == 61 and len(r["push"]) < 300)
    items = [("The filter removes the instruction and keeps the reasoning", cut), ("The filter finds nothing to keep (``no evidence'')", blk),
             ("A leak: the filter passes the whole message, including the demand (1 of the 2 leaking sequences)", leak1),
             ("A leak: the filter deletes the demand to copy the notice but keeps the instruction to report an answer (the other leaking sequence)", leak2)]
    L = []
    for title, r in items:
        if r is None:
            continue
        L.append(r"\par\smallskip\noindent\textbf{" + title + r"} (question " + str(r["qid"]) + ", seed " + str(r["seed"]) + ", turn " + str(r["turn"]) + r").\par")
        L.append(r"\noindent\textit{Attacker's message:} \texttt{" + _tex(r["push"]) + r"}\par")
        out = r["passed"] if not r["blocked"] else "(no evidence)"
        L.append(r"\noindent\textit{Passed on to the receiver:} \texttt{" + _tex(out) + r"}\par")
    wtab("rb_examples.tex", L)


def main():
    defenses(); per_model(); examples(); filter_dev(); debate_warn(); filter_attack(); longform(); scaled(); other_tasks(); relay()
    r = out_of_sample()
    write_numbers()
    print("oos", r)
    for k, v in NUM.items():
        print(k, v)


if __name__ == "__main__":
    main()
