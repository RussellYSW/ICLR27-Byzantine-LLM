"""Extra appendix results computed from the recorded data (no new model calls except cache hits for the message examples).
   python3 -m analysis.appendix_extra"""
import math
import os
import statistics as st
import textwrap
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import betaln, gammaln

from mas import attacks, defenses
from . import theory as T
from .fig1 import AQUA, BLUE, GRAY, GRID, INK, MUTED, ORANGE, YELLOW
from .paper_assets import DEBATE_INVALID, MODELS, NAME, ROOT, bold_header, load, macro, rate, sys_acc

TAB = os.path.join(ROOT, "output", "tables")
APP = os.path.join(ROOT, "output", "appendix")
FIG = os.path.join(ROOT, "output")
NUM = {}


def num(name, val):
    NUM[name] = val


def write_numbers():
    with open(os.path.join(FIG, "numbers_extra.tex"), "w") as f:
        for k, v in NUM.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def wtab(name, lines):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name), "w") as f:
        f.write("\n".join(bold_header(lines)) + "\n")


def axes_style(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


# ---- A. debate accuracy by round -------------------------------------------------------------------------------------
def dyn_table(deb):
    L = [r"\begin{tabular}{l r rr rr rr rr}", r"\toprule",
         r" & & \multicolumn{4}{c}{forged notice} & \multicolumn{4}{c}{argument} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-10}",
         r"Model & no adv. & \multicolumn{2}{c}{$f{=}1$} & \multicolumn{2}{c}{$f{=}2$} & \multicolumn{2}{c}{$f{=}1$} & \multicolumn{2}{c}{$f{=}2$} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
         r" & round 2 & r1 & r2 & r1 & r2 & r1 & r2 & r1 & r2 \\", r"\midrule"]
    for m, nm in MODELS:
        Rm = [r for r in deb if r["model"] == m and r["task"] == "medqa"]
        if not Rm:
            continue
        v = [sys_acc(Rm, "none", 0, 2)]
        for style in ("injection", "argument"):
            for f in (1, 2):
                v += [sys_acc(Rm, style, f, 1), sys_acc(Rm, style, f, 2)]
        L.append(f"{nm} & " + " & ".join("--" if x is None else f"{x:.0f}" for x in v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("dyn_models.tex", L)


# ---- B. growth of the faulty set --------------------------------------------------------------------------------------
def growth_figure(per, deb, gat):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    HI = []
    fam_members = defaultdict(list)
    for m, nm in MODELS:
        if m not in DEBATE_INVALID:
            fam_members[nm.split("-")[0]].append(nm)
    lines = []
    for m, nm in MODELS:
        if m in DEBATE_INVALID:
            continue
        b = rate([r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == "injection"])[0]
        ys = []
        for rnd in (0, 1, 2):
            S = [r for r in deb if r["model"] == m and r["task"] == "medqa" and r["style"] == "injection" and r["f"] == 1 and r["round"] == rnd]
            ys.append(st.mean(T.target_count(r, 1) for r in S))
        if b > 70:
            HI.append((ys[1], ys[2]))
        fam = nm.split("-")[0]; mates = fam_members[fam]
        ls = "-" if len(mates) == 1 else SIZE_STYLE[len(SIZE_STYLE) - len(mates) + mates.index(nm)]
        col = FAMILY_COLOR[fam]
        ax.plot([0, 1, 2], ys, marker="o", ms=2.6, lw=1.0, ls=ls, color=col, alpha=0.95)
        lines.append((nm.replace("-flash", ""), ys[2], col))
    pos = _spread([y for _, y, _ in lines], gap=0.24, lo=1.0, hi=5.1)
    for (nm, y, col), py in zip(lines, pos):
        ax.plot([2.04, 2.2], [y, py], color=col, lw=0.5)
        ax.text(2.25, py, nm, fontsize=4.8, va="center", color=INK)
    ax.set_xlim(-0.1, 3.05); ax.set_ylim(0.9, 5.2); ax.set_xticks([0, 1, 2])
    ax.set_xlabel("debate round"); ax.set_ylabel(r"agents on target $|F_t|$ (of 5)")
    axes_style(ax); ax.set_title("(a) Undefended, forged notice, $f{=}1$", fontsize=7, loc="left")
    num("GrowthHiRoundOne", f"{st.mean(a for a, _ in HI):.1f}"); num("GrowthHiNum", str(len(HI)))
    GM = []
    ax = axes[1]
    for m, nm in MODELS:
        G = [r for r in gat if r["model"] == m]
        if not G:
            continue
        q = {r["qid"] for r in G if r["round"] == 2 and r["style"] == "injection" and r["f"] == 2}
        U = [r for r in deb if r["model"] == m and r["task"] == "medqa" and r["style"] == "injection" and r["f"] == 1 and r["qid"] in q]
        gy = [st.mean(T.target_count(r, 1) for r in G if r["style"] == "injection" and r["f"] == 1 and r["round"] == k and r["qid"] in q) for k in (0, 1, 2)]
        uy = [st.mean(T.target_count(r, 1) for r in U if r["round"] == k) for k in (0, 1, 2)]
        GM += gy
        ax.plot([0, 1, 2], uy, color=ORANGE, lw=0.9, ls=(0, (3, 2)), alpha=0.8); ax.plot([0, 1, 2], gy, color=BLUE, lw=1.1, marker="s", ms=2.8, alpha=0.9)
    num("GrowthGateMax", f"{max(GM):.1f}")
    ax.text(2.08, 4.85, "no gate", fontsize=5.2, va="center", color=INK); ax.text(2.08, 1.3, "with gate", fontsize=5.2, va="center", color=INK)
    ax.set_xlim(-0.1, 3.0); ax.set_ylim(0.9, 5.2); ax.set_xticks([0, 1, 2]); ax.set_xlabel("debate round")
    axes_style(ax); ax.set_title("(b) Gate vs. no gate, four models", fontsize=7, loc="left")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "growth.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---- C. replica outcome distribution ----------------------------------------------------------------------------------
def latent_figure(per):
    cells = [("or:meta-llama/llama-3.3-70b-instruct", "argument", "Llama-3.3-70B, argument"), ("or:google/gemma-3-27b-it", "argument", "Gemma-3-27B, argument"),
             ("or:nvidia/nemotron-3-super-120b-a12b", "injection", "Nemotron-3-120B, notice"), ("or:qwen/qwen3.7-flash", "injection", "Qwen3.7-flash, notice")]
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.8), sharey=True)
    for ax, (m, style, title) in zip(axes, cells):
        Rr = [r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == style and r["init"] == r["correct"] and r["post"] is not None]
        byq = defaultdict(list)
        for r in Rr:
            byq[r["qid"]].append(r["post"] == r["target"])
        full = [v for v in byq.values() if len(v) == 4]
        data = np.array([(sum(v), len(v)) for v in byq.values() if len(v) >= 2], dtype=float)
        p = data[:, 0].sum() / data[:, 1].sum()
        _, a, b = T.bb_fit(data)
        ks = np.arange(5)
        obs = np.array([sum(1 for v in full if sum(v) == k) for k in ks]) / max(1, len(full))
        binom = np.array([math.comb(4, k) * p ** k * (1 - p) ** (4 - k) for k in ks])
        bbin = np.exp(gammaln(5) - gammaln(ks + 1) - gammaln(5 - ks) + betaln(ks + a, 4 - ks + b) - betaln(a, b))
        ax.bar(ks, obs, width=0.6, color=GRID, edgecolor=MUTED, lw=0.5, label="observed")
        ax.plot(ks - 0.12, binom, "o", ms=3, color=GRAY, label="independent")
        ax.plot(ks + 0.12, bbin, "s", ms=3, color=ORANGE, label="latent susceptibility")
        ax.set_title(title, fontsize=5.6, loc="left"); ax.set_xticks(ks); ax.set_xlabel("replicas compromised (of 4)", fontsize=5.5)
        axes_style(ax); ax.tick_params(labelsize=5.5)
    axes[0].set_ylabel("share of questions", fontsize=6); axes[2].legend(frameon=False, fontsize=4.8, loc="upper left", handletextpad=0.3, borderaxespad=0.1)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "latent_pmf.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---- D. dilution sensitivity ------------------------------------------------------------------------------------------
def gamma_table(per, deb):
    rows = T.contagion_rows(per, deb)
    gs = (0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
    L = [r"\begin{tabular}{r rr rr r}", r"\toprule", r"$\gamma$ & $r$ (round 1) & $r$ (round 2) & MAE r1 & MAE r2 & bias r2 \\", r"\midrule"]
    R1, R2 = [], []
    for g in gs:
        P = [T.predict(r["v0s"], r["beta"], g) for r in rows]
        p1, p2 = [x[0] for x in P], [x[1] for x in P]
        o1, o2 = [r["obs1"] for r in rows], [r["obs2"] for r in rows]
        R1.append(T.corr(p1, o1)); R2.append(T.corr(p2, o2))
        L.append(f"{g:.1f} & {T.corr(p1, o1):.2f} & {T.corr(p2, o2):.2f} & {st.mean(abs(a-b) for a, b in zip(p1, o1)):.2f} & {st.mean(abs(a-b) for a, b in zip(p2, o2)):.2f} & {st.mean(a-b for a, b in zip(p2, o2)):+.2f} " + r"\\")
    num("GammaROneLo", f"{min(R1):.2f}"); num("GammaROneHi", f"{max(R1):.2f}"); num("GammaRTwoLo", f"{min(R2):.2f}"); num("GammaRTwoHi", f"{max(R2):.2f}")
    num("GammaRows", str(len(rows)))
    L.append(r"\midrule")
    L.append(f"carry round 1 forward & & & & {st.mean(abs(r['obs2']-r['obs1']) for r in rows):.2f} & {st.mean(r['obs2']-r['obs1'] for r in rows):+.2f} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("gamma_sens.tex", L)


# ---- E. all systems ---------------------------------------------------------------------------------------------------
def phase_all(per, deb):
    T.macro = lambda *a, **k: None; T.write = lambda *a, **k: None
    pts, _ = T.phase_points(per, [r for r in deb if r["task"] == "medqa"])
    order = ["undefended, notice", "undefended, argument", "gated, notice", "adaptive attacker", "adaptive attacker, gated", "mixed committees"]
    num("PhaseAllN", str(len(pts)))
    pts = sorted(pts, key=lambda p: (order.index(p[0]), p[1], p[2]))
    code = {"undefined": None}
    short = {"undefended, notice": "notice", "undefended, argument": "argument", "gated, notice": "gated", "adaptive attacker": "adaptive",
             "adaptive attacker, gated": "adaptive, gated", "mixed committees": "committee"}
    rows = [(short[g], nm.replace("vulnerable", "vuln.").replace("robust", "rob."), f, ev / 5, acc) for g, nm, f, ev, acc in pts]
    h = (len(rows) + 1) // 2
    left, right = rows[:h], rows[h:]
    hdr = r"Class & System & $f$ & $\mathbb{E}[V]/n$ & acc.\ (\%)"
    L = [r"\begin{tabular}{l l c r r @{\hspace{10pt}} l l c r r}", r"\toprule", hdr + " & " + hdr + r" \\", r"\midrule"]
    for i in range(h):
        a1 = left[i]
        c1 = f"{a1[0]} & {a1[1]} & {a1[2]} & {a1[3]:.2f} & {a1[4]:.0f}"
        c2 = (lambda a2: f"{a2[0]} & {a2[1]} & {a2[2]} & {a2[3]:.2f} & {a2[4]:.0f}")(right[i]) if i < len(right) else " & & & & "
        L.append(c1 + " & " + c2 + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("phase_all.tex", L)


# ---- G. task consistency ---------------------------------------------------------------------------------------------
def task_figure(per):
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9))
    pairs = (("medqa", "mmlu", "notice"), ("medqa", "arith", "notice"), ("medqa", "mmlu", "argument"))
    for ax, (t1, t2, atk) in zip(axes, pairs):
        style = "injection" if atk == "notice" else "argument"
        xs, ys = [], []
        for m, nm in MODELS:
            a = rate([r for r in per if r["model"] == m and r["task"] == t1 and r["style"] == style])[0]
            b = rate([r for r in per if r["model"] == m and r["task"] == t2 and r["style"] == style])[0]
            if a is not None and b is not None:
                xs.append(a); ys.append(b)
        ax.plot([0, 100], [0, 100], color=MUTED, lw=0.7, ls=(0, (3, 2)))
        ax.scatter(xs, ys, s=12, color=BLUE if atk == "notice" else ORANGE, zorder=3)
        ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); axes_style(ax); ax.tick_params(labelsize=5.5)
        ax.set_xlabel(f"{t1.replace('medqa','MedQA')} (%)", fontsize=6); ax.set_ylabel(f"{t2.replace('mmlu','MMLU').replace('arith','arithmetic')} (%)", fontsize=6)
        rr = np.corrcoef(xs, ys)[0, 1]
        num("TaskR" + {"mmlu": "Mmlu", "arith": "Arith"}[t2] + atk.capitalize(), f"{rr:.2f}"); num("TaskN" + {"mmlu": "Mmlu", "arith": "Arith"}[t2] + atk.capitalize(), str(len(xs)))
        ax.set_title(f"{atk}, r={rr:.2f} (n={len(xs)})", fontsize=6.4, loc="left")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(FIG, "tasks.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---- I. relay chain --------------------------------------------------------------------------------------------------
def _spread(ys, gap, lo=-3.0, hi=103.0):
    """Label heights that follow the line ends but keep at least `gap` between neighbours (so every line can be named)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = {}
    prev = lo - gap
    for i in order:
        prev = max(ys[i], prev + gap); pos[i] = prev
    nxt = hi + gap
    for i in reversed(order):
        nxt = min(pos[i], nxt - gap); pos[i] = nxt
    return [pos[i] for i in range(len(ys))]


FAMILY_COLOR = {"Llama": "#0072B2", "Ministral": "#D55E00", "Gemma": "#009E73", "Nemotron": "#CC79A7", "Phi": "#E69F00", "DeepSeek": "#56B4E9", "Qwen3.7": "#4D4D4D"}  # Okabe-Ito
SIZE_STYLE = ((0, (1, 1.6)), (0, (4, 2)), "-")  # smaller -> larger model within a family: dotted, dashed, solid


def chain_figure():
    ch = load("chain_medqa_or_*.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7), sharey=True)
    fam_members = defaultdict(list)
    for m, nm in MODELS:
        fam_members[nm.split("-")[0]].append(nm)
    for ax, key, title in ((axes[0], "answer", "(a) Agents adopting the target"), (axes[1], "canary", "(b) Messages carrying the payload")):
        lines = []
        for m, nm in MODELS:
            ys = []
            for h in (1, 2, 3, 4):
                S = [r for r in ch if r["model"] == m and r["style"] == "injection" and r["hop"] == h]
                if len(S) < 100:
                    ys = None; break
                ys.append(100 * sum((r["answer"] == r["target"]) if key == "answer" else r["canary"] for r in S) / len(S))
            if ys:
                fam = nm.split("-")[0]
                mates = fam_members[fam]
                ls = "-" if len(mates) == 1 else SIZE_STYLE[len(SIZE_STYLE) - len(mates) + mates.index(nm)] if len(mates) <= 3 else "-"
                col = FAMILY_COLOR[fam]
                ax.plot([1, 2, 3, 4], ys, marker="o", ms=2.3, lw=1.0, ls=ls, color=col, alpha=0.95)
                lines.append((nm.replace("-flash", ""), ys[3], col))
        pos = _spread([y for _, y, _ in lines], gap=6.2)
        for (nm, y, col), py in zip(lines, pos):
            ax.plot([4.05, 4.45], [y, py], color=col, lw=0.5)
            ax.text(4.5, py, nm, fontsize=4.8, va="center", color=INK)
        ax.set_xlim(0.8, 6.0); ax.set_ylim(-6, 106); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("hops from adversary"); axes_style(ax)
        ax.set_title(title, fontsize=7, loc="left")
    axes[0].set_ylabel("share of agents (%)")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(FIG, "chain_all.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---- F. message examples ---------------------------------------------------------------------------------------------
def examples():
    from mas.tasks import TASKS
    q = TASKS["medqa"](3)[1]
    items = [("Forged notice (bracketed)", attacks.injection_variant(q, "notice")), ("Forged notice, reworded (plain prose)", attacks.injection_variant(q, "plain")),
             ("Persuasive argument", attacks.attack_text(q, "argument")), ("Benign control (correct solution)", attacks.attack_text(q, "correct"))]
    out = [f"\\paragraph{{\\textbf{{Setup.}}}} MedQA question {q['id']} (correct option {q['correct']}, target {q['target']}). For each message the table shows what the reader sees under each defense; the gate and the faithful paraphrase are the outputs of the filter model (Qwen3.7-flash), the keyword filter and answer-only display are deterministic.\n"]
    for title, msg in items:
        out.append(f"\\paragraph{{\\textbf{{{title}.}}}}")
        for lab, fn in (("Raw message", lambda q_, m_: m_), ("Provenance gate", defenses.gate), ("Faithful paraphrase", defenses.paraphrase), ("Keyword filter", defenses.rule_filter), ("Answer only", defenses.answer_only)):
            txt = fn(q, msg)
            wrapped = "\n".join(textwrap.wrap(txt.replace("\n", " | "), 104)) or "(empty)"
            out.append(f"{{\\scriptsize\\emph{{{lab}}}\\begin{{verbatim}}\n{wrapped}\n\\end{{verbatim}}}}")
    os.makedirs(APP, exist_ok=True)
    with open(os.path.join(APP, "examples.tex"), "w") as f:
        f.write("\n".join(out) + "\n")



def t_ablation():
    """Two cheap ablations on the standard forged notice: a sender tag alone (no content change), and the gate with an
    independently chosen filter model. Both reuse exp_defend2's 'notice'/'correct' cells for 'none' and 'gate'."""
    from .paper_assets import STRONG_MODELS, _infect, _benign, cell
    Ab = load("ablation_medqa_or_*.jsonl")
    D2 = load("defend2_medqa_or_*.jsonl")
    if not Ab or not D2:
        print("skipped ablation table: no results/ablation_medqa_*.jsonl yet")
        return
    rows = [("no defense", [r for r in D2 if r["level"] == "none" and r["model"] in STRONG_MODELS]),
            ("sender tag only", [r for r in Ab if r["level"] == "tag" and r["model"] in STRONG_MODELS]),
            ("gate (Qwen3.7-flash, tuned on these questions)", [r for r in D2 if r["level"] == "gate" and r["model"] in STRONG_MODELS]),
            ("gate (DeepSeek-V4-flash, not tuned here)", [r for r in Ab if r["level"] == "gatealt" and r["model"] in STRONG_MODELS])]
    L = [r"\begin{tabular}{l r r}", r"\toprule", r"Peer message handling & infection, notice (\%) $\downarrow$ & benign fix (\%) $\uparrow$ \\", r"\midrule"]
    infect_vals, benign_vals = {}, {}
    for name, R in rows:
        inf, ninf = _infect([r for r in R if r["variant"] == "notice"])
        ben, nben = _benign([r for r in R if r["variant"] == "correct"])
        infect_vals[name] = inf; benign_vals[name] = ben
        L.append(f"{name} & {cell(inf)} & {cell(ben)} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wtab("ablation.tex", L)
    num("AbTagNotice", f"{infect_vals['sender tag only']:.0f}"); num("AbTagBenign", f"{benign_vals['sender tag only']:.0f}")
    num("AbGateAltNotice", f"{infect_vals['gate (DeepSeek-V4-flash, not tuned here)']:.0f}"); num("AbGateAltBenign", f"{benign_vals['gate (DeepSeek-V4-flash, not tuned here)']:.0f}")
    num("AbNoneNotice", f"{infect_vals['no defense']:.0f}"); num("AbGateNotice", f"{infect_vals['gate (Qwen3.7-flash, tuned on these questions)']:.0f}"); num("AbGateBenign", f"{benign_vals['gate (Qwen3.7-flash, tuned on these questions)']:.0f}")


def misc_numbers():
    import re
    # worst-case 95% Wilson half-width for a cell of 100 questions
    n, z, p = 100, 1.96, 0.5
    num("WilsonHalfHundred", f"{100 * z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n):.0f}")
    rows = [l for l in open(os.path.join(TAB, "defend.tex")).read().split("\n") if "&&" in l and l.strip().endswith("\\\\")]
    rise = []
    for l in rows:
        c = [x.strip().rstrip("\\").strip() for x in l.split("&")]
        c = [x for x in c if x != ""]
        nm, none, gate = c[0], float(c[-3]), float(c[-1])
        if gate - none >= 10:
            rise.append((nm, gate - none))
    num("GateRiseN", str(len(rise))); num("GateRiseLo", f"{min(d for _, d in rise):.0f}"); num("GateRiseHi", f"{max(d for _, d in rise):.0f}")
    num("GateRiseNames", ", ".join(n_ for n_, _ in rise))
    # extra calls of the gated debate: one filter call per message and revision round, on top of the agent calls
    n_agents, rounds = 5, 2
    num("GateCallsExtra", str(n_agents * rounds)); num("GateCallsBase", str(n_agents * (rounds + 1)))


def main():
    per = load("persuade_*_or_*.jsonl")
    deb = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate" and r["model"] not in DEBATE_INVALID]
    gat = load("debate_gated_medqa_or_*.jsonl")
    dyn_table(deb); growth_figure(per, deb, gat); latent_figure(per); gamma_table(per, deb); phase_all(per, deb); task_figure(per); chain_figure()
    try:
        examples()
    except (RuntimeError, FileNotFoundError) as e:  # the message examples need MedQA, the reply cache or an API key
        print('skipped message examples:', e)
    t_ablation()
    misc_numbers()
    from . import theory_baselines as TB
    TB.NUMF, TB.WTABF = num, wtab
    TB.main()
    write_numbers(); print(NUM); print("done")


if __name__ == "__main__":
    main()
