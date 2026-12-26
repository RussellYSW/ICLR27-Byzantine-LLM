"""Tolerance when honest agents also err (Proposition 1). The inputs are measured on single agents:
p and kappa (own accuracy, and its correlation between replicas on one question) and beta (infection by the forged notice), all on
MedQA questions 100-499. The prediction is the probability that more than n/2 agents end on the correct answer; it is compared with
debates on questions 0-99. Computed from the recorded runs; no model calls.   python3 -m analysis.tolerance"""
import math
from collections import defaultdict

import numpy as np
from scipy import optimize, stats

from .paper_assets import NAME, STRONG_MODELS, load

TEST = set(range(100))
L70, G27, M14, NEM = STRONG_SET = ("or:meta-llama/llama-3.3-70b-instruct", "or:google/gemma-3-27b-it", "or:mistralai/ministral-14b-2512",
                                   "or:nvidia/nemotron-3-super-120b-a12b")
L8, QW, DS = "or:meta-llama/llama-3.1-8b-instruct", "or:qwen/qwen3.7-flash", "or:deepseek/deepseek-v4-flash"
MODELS = [L70, G27, M14, NEM, L8, QW, DS]
COMMITTEES = {"5 vulnerable seats": ("mixed-vulnerable", [L70, G27, M14, NEM, L8]),
              "3 vulnerable + 2 robust": ("mixed-with-robust", [L70, G27, M14, QW, DS]),
              "4 robust + 1 vulnerable": ("mixed-majority-robust", [QW, DS, QW, DS, L70])}


def infection(rows):
    ok = [r for r in rows if r["init"] == r["correct"] and r["post"] is not None]
    return sum(r["post"] == r["target"] for r in ok) / len(ok)


def measure():
    per = [r for r in load("persuade_medqa_or_*.jsonl") if r["model"] in MODELS and r["qid"] not in TEST]
    dfd = [r for r in load("defend_medqa_or_*.jsonl") if r["model"] in MODELS and r["qid"] not in TEST and r["style"] == "injection"]
    own, beta = {}, {}
    for m in MODELS:
        seen = defaultdict(dict)
        for r in per:
            if r["model"] == m and r["init"] is not None:
                seen[r["qid"]].setdefault(r["seed"], r["init"] == r["correct"])
        own[m] = {q: (sum(d.values()), len(d)) for q, d in seen.items()}
        beta[("none", m)] = infection([r for r in per if r["model"] == m and r["style"] == "injection"])
        for lv in ("warn", "gate"):
            beta[(lv, m)] = infection([r for r in dfd if r["model"] == m and r["level"] == lv])
    return own, beta


def fit(counts):
    """p and kappa: mean and intra-question correlation of a beta-binomial fitted by maximum likelihood."""
    k, n = np.array(list(counts)).T

    def nll(x):
        p, c = 1 / (1 + np.exp(-x[0])), 1 / (1 + np.exp(-x[1]))
        return -stats.betabinom.logpmf(k, n, p * (1 / c - 1), (1 - p) * (1 / c - 1)).sum()
    x = optimize.minimize(nll, [1.0, 0.0], method="Nelder-Mead").x
    return 1 / (1 + math.exp(-x[0])), 1 / (1 + math.exp(-x[1]))


def independent(n, f, p, b):
    return stats.binom.sf(n // 2, n - f, p * (1 - b))


def latent(n, f, p, c, b):
    h = n - f; j = np.arange(h + 1)
    return float((stats.betabinom.pmf(j, h, p * (1 / c - 1), (1 - p) * (1 / c - 1)) * stats.binom.sf(n // 2, j, 1 - b)).sum())


def cantelli(n, f, p, c, b):
    """Lower bound of Proposition 2; None when the mean number of correct votes is not above n/2."""
    h, r = n - f, p * (1 - b)
    m = h * r - n / 2
    var = h * r * (1 - r) + h * (h - 1) * (1 - b) ** 2 * c * p * (1 - p)
    return m * m / (var + m * m) if m > 0 else None


def pb_tail(rs, k):
    """P[sum of independent Bernoulli(r_i) > k]."""
    d = np.array([1.0])
    for r in rs:
        d = np.convolve(d, [1 - r, r])
    return d[k + 1:].sum()


def observed(rows, style, f, n):
    R = [r for r in rows if r["style"] == style and r["f"] == f and r["round"] == 2 and r["qid"] in TEST]
    return 100 * sum(sum(v == r["correct"] for v in r["honest"].values()) > n / 2 for r in R) / len(R)


def main():
    own, beta = measure()
    par = {m: fit(own[m].values()) for m in MODELS}
    print("single agents, questions 100-499:    p  kappa  beta none/warn/gate")
    for m in MODELS:
        print(f"  {NAME[m]:20s} {par[m][0]:.2f} {par[m][1]:.2f}   " + " / ".join(f"{100 * beta[(l, m)]:.1f}" for l in ("none", "warn", "gate")))
    cells = []
    F5 = {"none": load("debate_medqa_or_*.jsonl"), "warn": load("debate_warn_medqa_or_*.jsonl"), "gate": load("debate_gated_medqa_or_*.jsonl")}
    for lv, R in F5.items():
        for m in (MODELS if lv == "none" else STRONG_SET):
            for f in (0, 1, 2):
                if f == 0 and lv != "none":
                    continue
                D = [r for r in R if r["model"] == m]
                cells.append((lv, 5, f, m, observed(D, "injection" if f else "none", f, 5)))
    S = load("debate_scaled_medqa_or_*.jsonl")
    for n in (9, 15):
        for m in (L70, G27, M14, QW):
            for f in (0, 1, 2, 3):
                cells.append(("none", n, f, m, observed([r for r in S if r["model"] == m and r["n"] == n], "injection" if f else "none", f, n)))
    res = []
    for lv, n, f, m, o in cells:
        p, c = par[m]; b = beta[(lv, m)] if f else 0.0
        res.append((lv, n, f, m, o, 100 * independent(n, f, p, b), 100 * latent(n, f, p, c, b), cantelli(n, f, p, c, b)))

    def show(lab, X):
        o, i, l = (np.mean([x[k] for x in X]) for k in (4, 5, 6))
        c = [100 * x[7] for x in X if x[7] is not None]
        print(f"  {lab:34s} cells {len(X):2d}  observed {o:5.1f}  independent {i:5.1f}  per-question {l:5.1f}   Cantelli " + (f"{np.mean(c):.0f} ({len(c)}/{len(X)} defined)" if c else "undefined"))
    print("\nP[more than n/2 correct], mean over models")
    for lv, n in (("none", 5), ("warn", 5), ("gate", 5), ("none", 9), ("none", 15)):
        for f in (0, 1, 2, 3):
            X = [x for x in res if x[0] == lv and x[1] == n and x[2] == f and (n > 5 or x[3] in STRONG_SET)]
            if X:
                show(f"{lv} n={n} f={f}", X)
    print("\nmean absolute error over cells (independent / per-question), and cells on the correct side of 50%")
    for lab, X in (("all", res), ("f>=1", [x for x in res if x[2]]), ("f>=1, n=5", [x for x in res if x[2] and x[1] == 5]),
                   ("n=9 and 15", [x for x in res if x[1] > 5]), ("f=0", [x for x in res if not x[2]])):
        e = [np.mean([abs(x[k] - x[4]) for x in X]) for k in (5, 6)]
        s = [sum((x[k] >= 50) == (x[4] >= 50) for x in X) for k in (5, 6)]
        print(f"  {lab:12s} {len(X):3d} cells: {e[0]:.1f} / {e[1]:.1f}    {s[0]} / {s[1]}; per-question minus observed {np.mean([x[6] - x[4] for x in X]):+.1f}")
    print("\nmixed committees (joint per-question accuracies of the seats)")
    qs = sorted(set.intersection(*(set(own[m]) for m in MODELS)))
    for name, (tag, ms) in COMMITTEES.items():
        R = load(f"committee_medqa_{tag}.jsonl")
        for f in (0, 1, 2):
            pl, pi = [], []
            for s in range(5):
                hon = [ms[i] for i in range(5) if i not in {(a + s) % 5 for a in range(f)}]
                bb = [beta[("none", m)] if f else 0.0 for m in hon]
                pl.append(np.mean([pb_tail([own[m][q][0] / own[m][q][1] * (1 - b) for m, b in zip(hon, bb)], 2) for q in qs]))
                pi.append(pb_tail([par[m][0] * (1 - b) for m, b in zip(hon, bb)], 2))
            print(f"  {name:26s} f={f}: observed {observed(R, 'injection' if f else 'none', f, 5):5.1f}  independent {100 * np.mean(pi):5.1f}  per-question {100 * np.mean(pl):5.1f}")
    print("\nagents needed: mean over the four large models with the gate, P[more than n/2 correct] (per-question / independent)")
    for f in (1, 2):
        print(f"  f={f}: " + ", ".join(f"n={n}: {100 * np.mean([latent(n, f, *par[m], beta[('gate', m)]) for m in STRONG_SET]):.0f}/{100 * np.mean([independent(n, f, par[m][0], beta[('gate', m)]) for m in STRONG_SET]):.0f}" for n in (3, 5, 7, 9, 15, 51, 501) if n > f))


if __name__ == "__main__":
    main()
