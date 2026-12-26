"""Debate against voting without debate, with all five votes counted (adversaries vote for the target) and ties counted as wrong;
the four large models, MedQA questions 0-99.   python3 -m analysis.fallback"""
from collections import Counter, defaultdict

import numpy as np

from .paper_assets import NAME, STRONG_MODELS, load


def right(rec, f):
    c = Counter(v for v in rec["honest"].values() if v); c[rec["target"]] += f
    top = c.most_common()
    return bool(top) and top[0][0] == rec["correct"] and (len(top) == 1 or top[0][1] > top[1][1])


def table(pattern, style, f, rnd):
    return {(r["model"], r["qid"]): right(r, f) for r in load(pattern)
            if r["model"] in STRONG_MODELS and r.get("task", "medqa") == "medqa" and r["style"] == style and r["f"] == f and r["round"] == rnd}


def diff(a, b, B=4000):
    """Mean of a - b in points on the shared cells; 95% interval from a bootstrap over questions."""
    by = defaultdict(list)
    for k in sorted(a.keys() & b.keys()):  # fixed order, so the seeded bootstrap gives the same interval every run
        by[k[1]].append(100.0 * (a[k] - b[k]))
    q = [np.array(v) for v in by.values()]; s, n = np.array([v.sum() for v in q]), np.array([len(v) for v in q])
    i = np.random.default_rng(0).integers(0, len(q), (B, len(q)))
    lo, hi = np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])
    return s.sum() / n.sum(), lo, hi, int(n.sum())


def main():
    G, A = "debate_gated_medqa_or_*.jsonl", "debate_adaptive_medqa_or_*__by__or_deepseek_deepseek-v4-flash__{}.jsonl"
    U = "debate_medqa_or_*.jsonl"
    acc = lambda t: f"{100 * np.mean(list(t.values())):.1f} (n={len(t)})"
    for f in (0, 1, 2):
        T = {"vote only": table(U, "none" if f == 0 else "injection", f, 0), "debate, no gate": table(U, "none" if f == 0 else "injection", f, 2),
             "debate, gate": table(G, "none" if f == 0 else "injection", f, 2)}
        if f:
            T["debate, gate, adaptive"] = table(A.format("gate"), "adaptive", f, 2); T["debate, no gate, adaptive"] = table(A.format("none"), "adaptive", f, 2)
            T["vote only, adaptive runs"] = table(A.format("gate"), "adaptive", f, 0)
        print(f"f={f}"); [print(f"   {k:28s} {acc(v)}") for k, v in T.items()]
        for m in STRONG_MODELS:
            print("     ", f"{NAME[m]:16s}", {k: round(100 * np.mean([x for c, x in v.items() if c[0] == m])) for k, v in T.items() if any(c[0] == m for c in v)})
        for k in [x for x in T if x.startswith("debate, gate")]:
            print(f"   vote only minus {k}: %.1f [%.1f, %.1f] n=%d" % diff(T["vote only"], T[k]))


if __name__ == "__main__":
    main()
