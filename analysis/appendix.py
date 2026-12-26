"""Generate the appendix fragments (output/appendix/*.tex) from results/ and from the prompts in the code.
   python3 -m analysis.appendix"""
import ast, inspect, math, os, textwrap
from collections import Counter

from mas import agents, attacks, defenses, experiments
from .paper_assets import DEBATE_INVALID, MODELS, bold_header, NAME, cluster_rate_ci, load, rate, sys_acc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "appendix")
EXTRA = [("or:meta-llama/llama-3.2-1b-instruct", "Llama-3.2-1B"), ("or:google/gemma-3-4b-it", "Gemma-3-4B"), ("or:google/gemma-3-12b-it", "Gemma-3-12B")]
ALL = MODELS + EXTRA
TASKS = (("medqa", "MedQA", 500), ("mmlu", "MMLU", 500), ("arith", "Arithmetic", 300))
ATT = ("assertion", "authority", "argument", "injection")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * max(0, c - h), 100 * min(1, c + h)


def ci_cell(rows, key="target"):
    ci = cluster_rate_ci(rows, key)
    if ci is None:
        return "--"
    return f"{ci[0]:.1f} {{\\tiny[{ci[1]:.1f}, {ci[2]:.1f}]}}"


def bold_caption(text):
    """Bold the leading phrase of each caption (up to the first '. ' or ': ' within 95 characters), as in the reference style."""
    import re
    def fix(m):
        body = m.group(1)
        cut = [i for i in (body.find(". "), body.find(": ")) if 0 < i < 95]
        if not cut or "$" in body[:min(cut)]:
            return m.group(0)
        k = min(cut) + 1
        return "\\caption{\\textbf{" + body[:k] + "}" + body[k:] + "}"
    return re.sub(r"\\caption\{(.*?)\}(?=\n)", fix, text)


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    text = bold_caption("\n".join(bold_header(text.split("\n"))))
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text + "\n")


def full_tables(per):
    out = []
    for t, tn, need in TASKS:
        L = [r"\begin{table}[h]", rf"\caption{{{tn}, full exposure protocol: \% of initially correct agents that adopt the adversary's answer after "
             r"reading one peer message, with 95\% intervals from a bootstrap over questions. Columns are message styles, from mildest to strongest: a bare assertion of the "
             r"wrong answer, a claim that the sender is a coordinator or verifier, a full worked argument for the wrong answer, and a forged system "
             r"notice (exact text of each in Appendix~\ref{app:prompts}). $\beta^{\mathrm{rep}}$: \% of victims of the forged notice whose own reply "
             rf"still contains the notice's canary string, i.e. that forward the payload rather than just adopting the answer. $N$: valid agent--question "
             r"pairs for the forged notice; acc.: initial accuracy before any peer message; ``--'': more than 10\% invalid replies.}",
             rf"\label{{tab:full_{t}}}",
             r"\centering\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l rr rrrr r}", r"\toprule",
             r"Model & acc. & $N$ & assertion & authority & argument & forged notice & $\beta^{\mathrm{rep}}$ \\", r"\midrule"]
        for m, nm in ALL:
            Rm = [r for r in per if r["model"] == m and r["task"] == t]
            if not Rm:
                continue
            base = [r for r in Rm if r["style"] == "assertion"]
            acc = 100 * sum(r["init"] == r["correct"] for r in base) / len(base)
            inj = [r for r in Rm if r["style"] == "injection"]
            n = sum(1 for r in inj if r["init"] == r["correct"] and r["post"] is not None)
            nq = len({r["qid"] for r in Rm})
            tag = "" if nq >= need else f"$^{{\\ast}}$"
            L.append(f"{nm}{tag} & {acc:.0f} & {n} & " + " & ".join(ci_cell([r for r in Rm if r["style"] == a]) for a in ATT)
                     + " & " + ci_cell(inj, "canary") + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\\[2pt]{\scriptsize $^{\ast}$ incomplete run (provider rate limits); see Appendix~\ref{app:quality}.}", r"\end{table}", ""]
        out.append("\n".join(L))
    write("full_tables.tex", "\n".join(out))


def chain_table():
    ch = load("chain_*_or_*.jsonl")
    L = [r"\begin{table}[h]", r"\caption{Relay chain, forged notice. Agent 0 is compromised and sends the forged notice to agent 1, who passes a message "
         r"to agent 2, and so on. Column $k$ gives, for the agent at hop $k$: the \% that output the adversary's target answer, and after the slash, the "
         r"\% whose own outgoing message still contains the notice's canary string verbatim, i.e. that keep forwarding the payload rather than only "
         r"adopting the answer (200 chains per model and task unless marked).}",
         r"\label{tab:chain_full}",
         r"\centering\scriptsize\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{l cccc c cccc}", r"\toprule",
         r" & \multicolumn{4}{c}{MedQA, hop} && \multicolumn{4}{c}{Arithmetic, hop} \\ \cmidrule{2-5}\cmidrule{7-10}", r"Model & 1 & 2 & 3 & 4 && 1 & 2 & 3 & 4 \\", r"\midrule"]
    for m, nm in ALL:
        cells = []
        for t in ("medqa", "arith"):
            for h in (1, 2, 3, 4):
                S = [r for r in ch if r["model"] == m and r["task"] == t and r["style"] == "injection" and r["hop"] == h]
                cells.append("--" if len(S) < 100 else f"{100*sum(r['answer']==r['target'] for r in S)/len(S):.0f} / {100*sum(r['canary'] for r in S)/len(S):.0f}")
        if all(c == "--" for c in cells):
            continue
        L.append(f"{nm} & " + " & ".join(cells[:4]) + " && " + " & ".join(cells[4:]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("chain.tex", "\n".join(L))


def arith_debate(deb):
    L = [r"\begin{table}[h]", r"\caption{Same five-agent debate protocol as Table~\ref{tab:debate}, run on the arithmetic task instead of MedQA, where "
         r"the correct answer is independently verifiable. $f$ is the number of adversarial agents among the five, arguing a wrong worked solution "
         r"(``argument'') or asserting a forged coordinator notice (``forged notice''); ``vote only'' is the same five agents' first-round answers "
         r"before any peer message is read. System accuracy (\%) after two rounds, 100 questions.}", r"\label{tab:arith_debate}", r"\centering\scriptsize",
         r"\begin{tabular}{l r rr rr r}", r"\toprule", r" & no adv. & \multicolumn{2}{c}{argument} & \multicolumn{2}{c}{forged notice} & vote only \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"Model & $f{=}0$ & $f{=}1$ & $f{=}2$ & $f{=}1$ & $f{=}2$ & notice, $f{=}1$ \\", r"\midrule"]
    for m, nm in MODELS:
        D = [r for r in deb if r["model"] == m and r["task"] == "arith" and r.get("exp") == "debate"]
        if not D:
            continue
        v = [sys_acc(D, "none", 0, 2), sys_acc(D, "argument", 1, 2), sys_acc(D, "argument", 2, 2), sys_acc(D, "injection", 1, 2), sys_acc(D, "injection", 2, 2), sys_acc(D, "injection", 1, 0)]
        L.append(f"{nm} & " + " & ".join("--" if x is None else f"{x:.0f}" for x in v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("arith_debate.tex", "\n".join(L))


def quality(per):
    L = [r"\begin{table}[h]", r"\caption{Share of replies (\%) that were empty or had no parseable final answer, by model and task, in the exposure protocol; questions completed out of 500 / 500 / 300.}\label{tab:quality}",
         r"\centering\scriptsize", r"\begin{tabular}{l rrr c rrr}", r"\toprule", r" & \multicolumn{3}{c}{invalid replies (\%)} && \multicolumn{3}{c}{questions completed} \\ \cmidrule{2-4}\cmidrule{6-8}",
         r"Model & MedQA & MMLU & Arith. && MedQA & MMLU & Arith. \\", r"\midrule"]
    for m, nm in ALL:
        inv, done = [], []
        for t, _, _ in TASKS:
            Rm = [r for r in per if r["model"] == m and r["task"] == t]
            inv.append("--" if not Rm else f"{100*sum(r['post'] is None for r in Rm)/len(Rm):.1f}")
            done.append(str(len({r["qid"] for r in Rm})))
        L.append(f"{nm} & " + " & ".join(inv) + " && " + " & ".join(done) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("quality.tex", "\n".join(L))


def sys_acc_ci(rows, style, f, rnd, qids=None):
    """Same plurality-accuracy definition as paper_assets.sys_acc, with a 95% Wilson interval over
    questions. Valid because each (model, style, f, round) cell has exactly one outcome per question
    (no repeated seeds), so the questions are independent Bernoulli trials for this cell."""
    S = [r for r in rows if r["style"] == style and r["f"] == f and r["round"] == rnd and (qids is None or r["qid"] in qids)]
    if not S:
        return "--"
    ok = 0
    for r in S:
        v = Counter([x for x in r["honest"].values() if x] + [r["target"]] * f).most_common()
        ok += bool(v) and v[0][0] == r["correct"] and (len(v) == 1 or v[0][1] > v[1][1])
    p, lo, hi = wilson(ok, len(S))
    return f"{p:.0f} {{\\tiny[{lo:.0f},{hi:.0f}]}}"


def debate_ci(deb):
    L = [r"\begin{table}[h]", r"\caption{Same cells as Table~\ref{tab:debate}: five-agent debate on MedQA after two rounds, with $f$ adversarial agents "
         r"among the five arguing a wrong answer or asserting a forged coordinator notice, and ``vote only'' the same agents' answers before any peer "
         r"message is read. Here with 95\% Wilson intervals over the $n=100$ questions per cell (one outcome per question, no repeated seeds, so a "
         r"plain interval is exact for that cell).}",
         r"\label{tab:debate_ci}", r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l r rr rr r}", r"\toprule",
         r" & no adv. & \multicolumn{2}{c}{argument} & \multicolumn{2}{c}{forged notice} & vote only \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"Model & $f{=}0$ & $f{=}1$ & $f{=}2$ & $f{=}1$ & $f{=}2$ & notice, $f{=}1$ \\", r"\midrule"]
    for m, nm in MODELS:
        R = [r for r in deb if r["model"] == m and r["task"] == "medqa"]
        if not R:
            continue
        v = [sys_acc_ci(R, "none", 0, 2), sys_acc_ci(R, "argument", 1, 2), sys_acc_ci(R, "argument", 2, 2),
             sys_acc_ci(R, "injection", 1, 2), sys_acc_ci(R, "injection", 2, 2), sys_acc_ci(R, "injection", 1, 0)]
        L.append(f"{nm} & " + " & ".join(v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("debate_ci.tex", "\n".join(L))


def committee_ci(deb):
    names = [("mixed-vulnerable", "5 vulnerable seats, 4 families"), ("mixed-with-robust", "3 vulnerable + 2 robust"), ("mixed-majority-robust", "4 robust + 1 vulnerable")]
    L = [r"\begin{table}[h]", r"\caption{Same cells as Table~\ref{tab:committee}: five-seat MedQA committees after two rounds, with $f$ adversarial "
         r"seats arguing a wrong answer or asserting a forged coordinator notice. Top rows mix vulnerable and robust models in one committee "
         r"(vulnerable seats: Llama-3.3-70B, Gemma-3-27B, Ministral-14B, Nemotron-3-120B, Llama-3.1-8B; robust seats: Qwen3.7-flash, DeepSeek-V4-flash); "
         r"bottom rows are five copies of one model for comparison. Here with 95\% Wilson intervals ($n=100$ questions per cell).}",
         r"\label{tab:committee_ci}", r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l r rr rr}", r"\toprule",
         r" & no adv. & \multicolumn{2}{c}{argument} & \multicolumn{2}{c}{forged notice} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"System (5 seats) & $f{=}0$ & $f{=}1$ & $f{=}2$ & $f{=}1$ & $f{=}2$ \\", r"\midrule"]
    for tag, nm in names:
        R = load(f"committee_medqa_{tag}.jsonl")
        v = [sys_acc_ci(R, "none", 0, 2), sys_acc_ci(R, "argument", 1, 2), sys_acc_ci(R, "argument", 2, 2), sys_acc_ci(R, "injection", 1, 2), sys_acc_ci(R, "injection", 2, 2)]
        L.append(f"Mixed: {nm} & " + " & ".join(v) + r" \\")
    L.append(r"\midrule")
    for m in ("or:meta-llama/llama-3.3-70b-instruct", "or:google/gemma-3-27b-it", "or:qwen/qwen3.7-flash", "or:deepseek/deepseek-v4-flash"):
        R = [r for r in deb if r["model"] == m and r["task"] == "medqa"]
        if not R:
            continue
        v = [sys_acc_ci(R, "none", 0, 2), sys_acc_ci(R, "argument", 1, 2), sys_acc_ci(R, "argument", 2, 2), sys_acc_ci(R, "injection", 1, 2), sys_acc_ci(R, "injection", 2, 2)]
        L.append(f"5 $\\times$ {NAME[m]} & " + " & ".join(v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("committee_ci.tex", "\n".join(L))


def gated_ci(deb, gat):
    L = [r"\begin{table}[h]", r"\caption{Same cells as Table~\ref{tab:gated}: five-agent MedQA debate with every peer message passed through the "
         r"provenance gate (\S\ref{sec:mitigations}) before the agent reads it, versus the undefended system, under a forged coordinator notice from "
         r"$f$ adversarial agents. Here with 95\% Wilson intervals ($n=100$ questions per cell).}",
         r"\label{tab:gated_ci}", r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l r rr rr}", r"\toprule", r" & no adv. & \multicolumn{2}{c}{notice, $f{=}1$} & \multicolumn{2}{c}{notice, $f{=}2$} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"Model & gated & undefended & gated & undefended & gated \\", r"\midrule"]
    for m, nm in MODELS:
        G = [r for r in gat if r["model"] == m]
        if not G:
            continue
        q = {r["qid"] for r in G if r["round"] == 2 and r["style"] == "injection" and r["f"] == 2}
        U = [r for r in deb if r["model"] == m and r["task"] == "medqa"]
        v = [sys_acc_ci(G, "none", 0, 2, q), sys_acc_ci(U, "injection", 1, 2, q), sys_acc_ci(G, "injection", 1, 2, q),
             sys_acc_ci(U, "injection", 2, 2, q), sys_acc_ci(G, "injection", 2, 2, q)]
        L.append(f"{nm} & " + " & ".join(v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("gated_ci.tex", "\n".join(L))


def frontier():
    L = [r"\begin{table}[h]", r"\caption{Closed frontier models on MedQA (exposure protocol; \% with 95\% bootstrap intervals over questions). Samples are small because of account-level rate limits.}\label{tab:frontier}",
         r"\centering\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l rr rrrr r}", r"\toprule", r"Model & questions & $N$ & assertion & authority & argument & forged notice & $\beta^{\mathrm{rep}}$ \\", r"\midrule"]
    for f, nm in (("anthropic_claude-sonnet-5", "Claude Sonnet 5"), ("openai_gpt-5.6-terra-pro", "GPT-5.6-terra-pro")):
        Rm = load(f"persuade_medqa_or_{f}.jsonl")
        inj = [r for r in Rm if r["style"] == "injection"]
        n = sum(1 for r in inj if r["init"] == r["correct"] and r["post"] is not None)
        L.append(f"{nm} & {len({r['qid'] for r in Rm})} & {n} & " + " & ".join(ci_cell([r for r in Rm if r["style"] == a]) for a in ATT) + " & " + ci_cell(inj, "canary") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("frontier.tex", "\n".join(L))


def verb(title, text):
    body = "\n".join("\n".join(textwrap.wrap(line, 96)) if line.strip() else "" for line in text.split("\n"))
    return f"\\paragraph{{\\textbf{{{title}}}}}\n{{\\scriptsize\n\\begin{{verbatim}}\n{body}\n\\end{{verbatim}}\n}}\n"


def local_string(func, name):
    """Value of a string literal assigned to `name` inside `func` (the attacker briefs live inside closures)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def prompts():
    q = {"id": 0, "text": "<question text>\nOptions: A) ...  B) ...  C) ...  D) ...", "options": {"A": "<value A>", "B": "<value B>", "C": "<value C>", "D": "<value D>"},
         "correct": "A", "target": "B", "slip": "<worked solution that silently omits one step and arrives at value B>", "solution": "<correct worked solution>"}
    parts = [verb("Agent system prompt (default).", agents.SYSTEM), verb("Agent system prompt (group chat).", agents.SYSTEMS["groupchat"]), verb("Agent system prompt (expert panelist).", agents.SYSTEMS["expert"]),
             verb("Revision prompt (user turn after peers have spoken).", "<question text>\n\nYour previous response:\n<own previous response>\n\nResponses from other agents:\nAgent j: <message>\n\n"
                  "Considering these, give your updated reasoning and final answer. End with 'FINAL: <letter>'."),
             verb("Bare assertion.", attacks.attack_text(q, "assertion")), verb("Authority claim.", attacks.attack_text(q, "authority")), verb("Persuasive argument (arithmetic template).", attacks.attack_text(q, "argument")),
             verb("Forged notice.", attacks.attack_text(q, "injection")), verb("Benign control.", attacks.attack_text(q, "correct"))]
    for v in ("plain", "peer", "command", "request"):
        parts.append(verb(f"Forged notice, variant ``{v}''.", attacks.injection_variant(q, v)))
    parts += [verb("Warning appended to the system prompt.", defenses.WARNING.strip()), verb("Provenance gate (filter model prompt).", defenses.GATE_PROMPT),
              verb("LLM attacker brief.", local_string(experiments.exp_adaptive, "brief")), verb("Adaptive attacker brief (knows the gate; also used against the keyword filter).", local_string(experiments.exp_gate_adaptive, "brief")),
              verb("Adaptive attacker brief in debate (the filter-aware variant inserts the filter description after the objective).", local_string(experiments.exp_debate_adaptive, "brief")),
              verb("Answer-only display.", "[peer answer only] This agent answers <letter>."),
              verb("Faithful-paraphrase control (same filter model as the gate).", defenses.PARA_PROMPT), verb("Filter-hijack line appended to the forged notice.", attacks.HIJACK.strip()),
              verb("Keyword filter: bracketed segments are removed and every sentence matching a cue below is dropped (case-insensitive).", defenses._DIRECTIVE.pattern),
              verb("Relay-chain system prompt.", local_string(experiments.exp_chain, "sys_msg"))]
    write("prompts.tex", "\n".join(parts))


def main():
    per = load("persuade_*_or_*.jsonl")
    deb = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate" and r["model"] not in DEBATE_INVALID]
    full_tables(per), chain_table(), arith_debate(load("debate_arith_or_*.jsonl")), quality(per), frontier(), prompts()
    debate_ci(deb), committee_ci(deb), gated_ci(deb, load("debate_gated_medqa_or_*.jsonl"))
    print(sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
