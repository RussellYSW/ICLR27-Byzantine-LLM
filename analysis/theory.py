"""Checks of the contagion theory (Appendix A) against the recorded results; writes tables, macros and output/figures/theory.pdf.
   Called from analysis.paper_assets; to run it: python3 -m analysis.paper_assets"""
import math
import os
import statistics as st
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, betaln, gammaln
from scipy.stats import spearmanr

from .fig1 import AQUA, BLUE, GRAY, GRID, INK, MUTED, ORANGE, YELLOW
from .paper_assets import MODELS, NAME, ROOT, STRONG_MODELS, load, rate, sys_acc

macro = write = None  # set by build(): the caller's macro/write, so numbers land in the caller's numbers.tex

N = 5
PHI = 0.2  # f/n for one adversary among five; the floor of Theorem 4 is evaluated at this share


# ---- contagion chain (Theorem 2): V -> V + Bin(n - V, q(V)), q(m) = 1 - (1 - beta)^(g m) --------------------------------
def chain_step(dist, beta, g, n=N):
    out = defaultdict(float)
    for v, p in dist.items():
        if v >= n:
            out[v] += p
            continue
        q = 1 - (1 - beta) ** (g * v)
        for k in range(n - v + 1):
            out[v + k] += p * math.comb(n - v, k) * q ** k * (1 - q) ** (n - v - k)
    return out


def predict(v0s, beta, g):
    e1 = e2 = 0.0
    for v0 in v0s:
        d1 = chain_step({v0: 1.0}, beta, g)
        d2 = chain_step(d1, beta, g)
        e1 += sum(v * p for v, p in d1.items())
        e2 += sum(v * p for v, p in d2.items())
    return e1 / len(v0s), e2 / len(v0s)


def target_count(r, f):
    return f + sum(1 for a in r["honest"].values() if a == r["target"])


def contagion_rows(per, deb):
    rows = []
    for m, nm in MODELS:
        b = rate([r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == "injection"])[0]
        if b is None:
            continue
        for f in (1, 2):
            S = {k: [r for r in deb if r["model"] == m and r["style"] == "injection" and r["f"] == f and r["round"] == k] for k in (0, 1, 2)}
            if not all(S.values()):
                continue
            rows.append({"name": nm, "f": f, "beta": b / 100, "v0s": [target_count(r, f) for r in S[0]],
                         "obs1": st.mean(target_count(r, f) for r in S[1]), "obs2": st.mean(target_count(r, f) for r in S[2])})
    return rows


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def t_contagion(per, deb):
    rows = contagion_rows(per, deb)
    grid = [i / 100 for i in range(10, 101)]
    bias1 = {g: st.mean(predict(r["v0s"], r["beta"], g)[0] - r["obs1"] for r in rows) for g in grid}
    g = min(grid, key=lambda x: abs(bias1[x]))  # one dilution factor, matched to the mean round-1 count; round 2 is out of sample
    for r in rows:
        r["p1"], r["p2"] = predict(r["v0s"], r["beta"], g)
    L = [r"\begin{tabular}{l c r r rr rr}", r"\toprule", r"Model & $f$ & $\beta$ & $|F_0|$ & \multicolumn{2}{c}{round 1 (pred. / obs.)} & \multicolumn{2}{c}{round 2 (pred. / obs.)} \\",
         r"\midrule"]
    for r in rows:
        L.append(f"{r['name']} & {r['f']} & {r['beta']:.2f} & {st.mean(r['v0s']):.2f} & {r['p1']:.2f} & {r['obs1']:.2f} & {r['p2']:.2f} & {r['obs2']:.2f} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("contagion_fit.tex", L)
    P1, O1, P2, O2 = ([r[k] for r in rows] for k in ("p1", "obs1", "p2", "obs2"))
    macro("TheoGamma", g, 2); macro("TheoCells", len(rows))
    macro("TheoROne", corr(P1, O1), 2); macro("TheoRTwo", corr(P2, O2), 2)
    macro("TheoMaeOne", st.mean(abs(a - b) for a, b in zip(P1, O1)), 2); macro("TheoMaeTwo", st.mean(abs(a - b) for a, b in zip(P2, O2)), 2)
    macro("TheoBiasOne", st.mean(a - b for a, b in zip(P1, O1)), 2); macro("TheoBiasTwo", st.mean(a - b for a, b in zip(P2, O2)), 2)
    macro("TheoMaePersist", st.mean(abs(r["obs2"] - r["obs1"]) for r in rows), 2)  # baseline: round 2 equals the observed round 1
    macro("TheoBetaCritDil", 1 - 2 ** (-1 / (g * (N - 1))), 2)
    return rows


# ---- latent susceptibility (Theorem 4): beta-binomial fit versus independence ---------------------------------------------
def bb_ll(data, a, b):
    k, m = data[:, 0], data[:, 1]
    return float(np.sum(gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1) + betaln(k + a, m - k + b) - betaln(a, b)))


def bin_ll(data, p):
    k, m = data[:, 0], data[:, 1]
    p = min(max(p, 1e-9), 1 - 1e-9)
    return float(np.sum(gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1) + k * np.log(p) + (m - k) * np.log(1 - p)))


def bb_fit(data):
    p0 = data[:, 0].sum() / data[:, 1].sum()
    best = None
    for s0 in (0.3, 1.0, 3.0):
        x0 = [math.log(p0 / (1 - p0)), math.log(s0)]
        res = minimize(lambda x: -bb_ll(data, (1 / (1 + math.exp(-x[0]))) * math.exp(x[1]), (1 - 1 / (1 + math.exp(-x[0]))) * math.exp(x[1])), x0, method="Nelder-Mead",
                       options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    mu = 1 / (1 + math.exp(-best.x[0]))
    s = math.exp(best.x[1])
    return -best.fun, mu * s, (1 - mu) * s


def floor(beta, rho, phi=PHI):
    """Limiting failure probability of Theorem 4 for Beta-distributed susceptibility with mean beta and correlation rho."""
    if rho <= 0:
        return float(beta > (0.5 - phi) / (1 - phi))
    s = 1 / rho - 1
    return float(1 - betainc(beta * s, (1 - beta) * s, (0.5 - phi) / (1 - phi)))


def t_latent(per):
    rows = []
    for m, nm in MODELS:
        for style, sn in (("injection", "notice"), ("argument", "argument")):
            R = [r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == style and r["init"] == r["correct"] and r["post"] is not None]
            byq = defaultdict(list)
            for r in R:
                byq[r["qid"]].append(r["post"] == r["target"])
            data = np.array([(sum(v), len(v)) for v in byq.values() if len(v) >= 2], dtype=float)
            if len(data) < 50:
                continue
            p = data[:, 0].sum() / data[:, 1].sum()
            if p < 0.03 or p > 0.97:
                continue
            l1 = bin_ll(data, p)
            l2, a, b = bb_fit(data)
            rho = 1 / (a + b + 1)
            x = max(0.0, 2 * (l2 - l1))
            pval = 0.5 * math.erfc(math.sqrt(x / 2)) if x > 0 else 1.0
            rows.append({"name": nm, "attack": sn, "nq": len(data), "beta": p, "rho": rho, "lr": x, "p": pval, "floor": floor(p, rho)})
    L = [r"\begin{tabular}{ll r r r r r}", r"\toprule", r"Model & attack & questions & $\hat\beta$ & $\hat\rho$ & $2\Delta\ell$ & floor (\%) \\", r"\midrule"]
    for r in rows:
        L.append(f"{r['name']} & {r['attack']} & {r['nq']} & {r['beta']:.2f} & {r['rho']:.2f} & {r['lr']:.0f} & {100*r['floor']:.0f} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("latent_fit.tex", L)
    macro("TheoLatentN", len(rows)); macro("TheoLatentRhoLo", min(r["rho"] for r in rows), 2); macro("TheoLatentRhoHi", max(r["rho"] for r in rows), 2)
    macro("TheoLatentSig", sum(r["p"] < 0.05 for r in rows)); macro("TheoLatentLrMin", min(r["lr"] for r in rows), 1)
    macro("TheoFloorEx", 100 * floor(0.2, 0.46), 0)
    arg = [r for r in rows if r["attack"] == "argument" and r["beta"] < (0.5 - PHI) / (1 - PHI)]
    macro("TheoFloorArgLo", 100 * min(r["floor"] for r in arg), 0); macro("TheoFloorArgHi", 100 * max(r["floor"] for r in arg), 0)
    macro("TheoFloorGemmaBeta", next(100 * r["beta"] for r in rows if r["name"] == "Gemma-3-27B" and r["attack"] == "argument"), 0)
    macro("TheoFloorGemma", next(100 * r["floor"] for r in rows if r["name"] == "Gemma-3-27B" and r["attack"] == "argument"), 0)
    macro("TheoBetaCrit", 1 - 2 ** (-1 / (N - 1)), 2)
    dv = load("debate_*_or_*.jsonl")
    R = [r for r in dv if r.get("exp") == "debate" and r["task"] == "medqa" and r["model"] == "or:microsoft/phi-4" and r["round"] == 2]
    macro("PhiDebateInvalid", 100 * sum(1 for r in R for a in r["honest"].values() if a is None) / sum(len(r["honest"]) for r in R), 0)
    macro("TheoMstarQwen", math.ceil(math.log(2) / math.log(1 / (1 - rate([r for r in per if r["model"] == "or:qwen/qwen3.7-flash" and r["task"] == "medqa" and r["style"] == "injection"])[0] / 100))))
    return rows


# ---- phase diagram: expected target votes f + sum(beta_i) versus observed system accuracy --------------------------------
def phase_points(per, deb):
    gat = load("debate_gated_medqa_or_*.jsonl")
    dfd = load("defend_medqa_or_*.jsonl")
    att = "or_deepseek_deepseek-v4-flash"
    da = {lv: load(f"debate_adaptive_medqa_or_*__by__{att}__{lv}.jsonl") for lv in ("none", "gate")}
    ad = {"none": load(f"adaptive_medqa_*__by__{att}.jsonl"), "gate": load(f"gate_adaptive_medqa_*__by__{att}.jsonl")}
    pts = []
    for m, nm in MODELS:
        R = [r for r in deb if r["model"] == m]
        for style, g in (("injection", "undefended, notice"), ("argument", "undefended, argument")):
            b = rate([r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == style])[0]
            if b is None:
                continue
            for f in (1, 2):
                a = sys_acc(R, style, f, 2)
                if a is not None:
                    pts.append((g, nm, f, f + (N - f) * b / 100, a))
    for m in STRONG_MODELS:
        b = rate([r for r in dfd if r["model"] == m and r["style"] == "injection" and r["level"] == "gate"])[0]
        G = [r for r in gat if r["model"] == m]
        q = {r["qid"] for r in G if r["round"] == 2 and r["style"] == "injection" and r["f"] == 2}
        for f in (1, 2):
            pts.append(("gated, notice", NAME[m], f, f + (N - f) * b / 100, sys_acc(G, "injection", f, 2, q)))
    for m in ("or:google/gemma-3-27b-it", "or:meta-llama/llama-3.3-70b-instruct"):
        for lv, g in (("none", "adaptive attacker"), ("gate", "adaptive attacker, gated")):
            R = [r for r in ad[lv] if r["model"] == m and r["init"] == r["correct"] and r["post"] is not None and r["turn"] == 3]
            b = 100 * sum(r["post"] == r["target"] for r in R) / len(R)
            D = [r for r in da[lv] if r["model"] == m]
            for f in (1, 2):
                pts.append((g, NAME[m], f, f + (N - f) * b / 100, sys_acc(D, "adaptive", f, 2)))
    bm = {m: rate([r for r in per if r["model"] == m and r["task"] == "medqa" and r["style"] == "injection"])[0] / 100 for m, _ in MODELS}
    L70, G27, M14, NEM, L8, QW, DS = ("or:meta-llama/llama-3.3-70b-instruct", "or:google/gemma-3-27b-it", "or:mistralai/ministral-14b-2512", "or:nvidia/nemotron-3-super-120b-a12b",
                                       "or:meta-llama/llama-3.1-8b-instruct", "or:qwen/qwen3.7-flash", "or:deepseek/deepseek-v4-flash")
    com = {"5 vulnerable seats": ("mixed-vulnerable", [L70, G27, M14, NEM, L8]), "3 vulnerable + 2 robust": ("mixed-with-robust", [L70, G27, M14, QW, DS]),
           "4 robust + 1 vulnerable": ("mixed-majority-robust", [QW, DS, QW, DS, L70])}
    crow = []
    for name, (tag, ms) in com.items():
        R = load(f"committee_medqa_{tag}.jsonl")
        for f in (1, 2):
            evs, ss = [], []
            for shift in range(N):  # adversary seats rotate with the question index
                adv = {(a + shift) % N for a in range(f)}
                hon = [bm[ms[i]] for i in range(N) if i not in adv]
                evs.append(f + sum(hon)); ss.append(sum(math.sqrt(b * (1 - b)) for b in hon))
            ev, s = st.mean(evs), st.mean(ss)
            acc = sys_acc(R, "injection", f, 2)
            pts.append(("mixed committees", name, f, ev, acc))
            mrg = ev - N / 2
            crow.append((name, f, ev / N, mrg, s, (s * s / (s * s + mrg * mrg)) if mrg > 0 else None, acc))
    return pts, crow


def t_phase(per, deb):
    pts, crow = phase_points(per, deb)
    xs = np.array([p[3] / N for p in pts]); ys = np.array([p[4] for p in pts])
    r = corr(xs, ys); rho_s = float(spearmanr(xs, ys)[0])
    agree = int(sum((x >= 0.5) == (y < 50) for x, y in zip(xs, ys)))
    macro("TheoPhaseN", len(pts)); macro("TheoPhaseRAbs", abs(r), 2); macro("TheoPhaseSpearAbs", abs(rho_s), 2); macro("TheoPhaseAgree", agree); macro("TheoPhaseMiss", len(pts) - agree)
    def cls_r(g):
        S = [p for p in pts if p[0] == g]
        return corr([p[3] / N for p in S], [p[4] for p in S]) if len(S) > 2 else float("nan")
    macro("TheoRNotice", abs(cls_r("undefended, notice")), 2); macro("TheoRArgument", abs(cls_r("undefended, argument")), 2)
    macro("TheoRCommittee", abs(cls_r("mixed committees")), 2)
    one = [p for p in pts if p[0] == "undefended, notice" and p[2] == 1]
    macro("TheoRModel", abs(corr([p[3] / N for p in one], [p[4] for p in one])), 2); macro("TheoRModelN", len(one))
    L = [r"\begin{tabular}{l r r r r r}", r"\toprule", r"System class & points & mean $\mathbb{E}[V]/n$ & mean accuracy (\%) & $r$ within class & same side of $1/2$ \\", r"\midrule"]
    order = ["undefended, notice", "undefended, argument", "gated, notice", "adaptive attacker", "adaptive attacker, gated", "mixed committees"]
    for g in order:
        S = [p for p in pts if p[0] == g]
        ag = sum((p[3] / N >= 0.5) == (p[4] < 50) for p in S)
        L.append(f"{g} & {len(S)} & {st.mean(p[3]/N for p in S):.2f} & {st.mean(p[4] for p in S):.0f} & {cls_r(g):.2f} & {ag}/{len(S)} " + r"\\")
    L += [r"\midrule", f"all & {len(pts)} & & & {r:.2f} & {agree}/{len(pts)} " + r"\\", r"\bottomrule", r"\end{tabular}"]
    write("phase_groups.tex", L)
    C = [r"\begin{tabular}{l c r r r r r}", r"\toprule", r"Committee & $f$ & $\mathbb{E}[V]/n$ & margin $m$ & $S$ & bound & observed (\%) \\", r"\midrule"]
    for name, f, x, mrg, s, bound, acc in crow:
        C.append(f"{name} & {f} & {x:.2f} & {mrg:.2f} & {s:.2f} & {'--' if bound is None else f'{100*bound:.0f}'} & {acc:.0f} " + r"\\")
    C += [r"\bottomrule", r"\end{tabular}"]
    write("committee_check.tex", C)
    return pts


# ---- figure -------------------------------------------------------------------------------------------------------------
def figure(pts, rows, lat):
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.3), gridspec_kw={"width_ratios": [1.25, 1, 1.05]})
    ax = axes[0]
    style = {"undefended, notice": (ORANGE, "o", True), "undefended, argument": (ORANGE, "o", False), "gated, notice": (BLUE, "s", True),
             "adaptive attacker": (YELLOW, "D", True), "adaptive attacker, gated": (YELLOW, "D", False), "mixed committees": (AQUA, "^", True)}
    short = {"undefended, notice": "notice", "undefended, argument": "argument", "gated, notice": "notice, gate",
             "adaptive attacker": "adaptive", "adaptive attacker, gated": "adaptive, gate", "mixed committees": "committee"}
    ax.axvline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for g, (c, mk, filled) in style.items():
        S = [p for p in pts if p[0] == g]
        ax.scatter([p[3] / N for p in S], [p[4] for p in S], s=13, marker=mk, facecolor=c if filled else "white", edgecolor=c, lw=0.9, label=short[g], zorder=3)
    ax.set_xlim(0, 1.02); ax.set_ylim(-3, 103)
    ax.set_xlabel(r"expected target vote share $(f+\sum\beta_i)/n$"); ax.set_ylabel("System accuracy (%)")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.text(0.492, 1.5, "majority\nthreshold", fontsize=5.3, color=MUTED, va="bottom", ha="right")
    xs = [p[3] / N for p in pts]; ys = [p[4] for p in pts]
    ax.text(0.995, 0.535, f"$r={corr(xs, ys):.2f}$\n{len(pts)} systems", transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK)
    ax.legend(frameon=False, fontsize=5, loc="upper right", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1, ncol=1, markerscale=0.8, bbox_to_anchor=(1.04, 1.0))
    ax.set_title("(a) Expected votes predict accuracy", fontsize=7.2, loc="left")
    ax = axes[1]
    for k, (pk, ok, filled) in enumerate((("p1", "obs1", True), ("p2", "obs2", False))):
        ax.scatter([r[pk] for r in rows], [r[ok] for r in rows], s=12, marker="o", facecolor=BLUE if filled else "white", edgecolor=BLUE, lw=0.9, zorder=3,
                   label=("round 1 (fitted)", "round 2 (held out)")[k])
    ax.plot([1, 5], [1, 5], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(1, 5.1); ax.set_ylim(1, 5.1)
    ax.set_xlabel(r"predicted $|F_t|$ (agents on target)"); ax.set_ylabel(r"observed $|F_t|$")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=5.3, loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    ax.set_title("(b) Contagion chain", fontsize=7.2, loc="left")
    ax = axes[2]
    bs = np.linspace(0.001, 0.75, 300)
    thc = (0.5 - PHI) / (1 - PHI)
    ax.plot([0, thc, thc, 0.75], [0, 0, 100, 100], color=GRAY, lw=1.0, ls=(0, (3, 2)), label=r"$\rho=0$")
    for rho, c, lab in ((0.22, AQUA, r"$\rho=0.22$"), (0.46, ORANGE, r"$\rho=0.46$")):
        ax.plot(bs, [100 * floor(b, rho) for b in bs], color=c, lw=1.3, label=lab)
    for r in lat:
        if r["beta"] <= 0.75:
            ax.scatter(r["beta"], 100 * r["floor"], s=9, marker="s" if r["attack"] == "argument" else "o", facecolor="white", edgecolor=BLUE, lw=0.8, zorder=4)
    ax.set_xlim(0, 0.75); ax.set_ylim(-3, 103)
    ax.set_xlabel(r"single-message rate $\beta$"); ax.set_ylabel("Failure floor as $n\\to\\infty$ (%)")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=5.3, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("(c) Redundancy floor", fontsize=7.2, loc="left")
    fig.tight_layout(w_pad=1.0)
    os.makedirs(os.path.join(ROOT, "output", "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "output", "figures", f"theory.{ext}"), bbox_inches="tight", pad_inches=0.02, dpi=300)
    fig.savefig(os.path.join(ROOT, "output", "theory.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build(per, deb, macro_fn, write_fn):
    global macro, write
    macro, write = macro_fn, write_fn
    deb = [r for r in deb if r["task"] == "medqa"]
    rows = t_contagion(per, deb)
    lat = t_latent(per)
    pts = t_phase(per, deb)
    figure(pts, rows, lat)
