"""The event of Proposition 1(ii) in the recorded debates: how often the target holds a majority
of the five votes, against the exact binomial probability computed from each model's single-message infection rate.
Computed from the recorded runs; no model calls.   python3 -m analysis.prop1_event"""
import math
from collections import defaultdict

from .paper_assets import STRONG_MODELS, _infect, load

N = 5
FILES = {"no defense": "debate_medqa_or_*.jsonl", "warning": "debate_warn_medqa_or_*.jsonl", "gate": "debate_gated_medqa_or_*.jsonl"}


def tail(h, b, k):
    """P[Bin(h, b) >= k]."""
    return sum(math.comb(h, i) * b ** i * (1 - b) ** (h - i) for i in range(max(k, 0), h + 1))


def strong(rows):
    return [r for r in rows if r["model"] in STRONG_MODELS and r.get("task", "medqa") == "medqa"]


def betas():
    d2, df = strong(load("defend2_medqa_or_*.jsonl")), strong(load("defend_medqa_or_*.jsonl"))
    out = {}
    for m in STRONG_MODELS:
        out[("no defense", m)] = _infect([r for r in d2 if r["model"] == m and r["level"] == "none" and r["variant"] == "notice"])[0] / 100
        out[("gate", m)] = _infect([r for r in d2 if r["model"] == m and r["level"] == "gate" and r["variant"] == "notice"])[0] / 100
        out[("warning", m)] = _infect([r for r in df if r["model"] == m and r["level"] == "warn" and r["style"] == "injection"])[0] / 100
    return out


def main():
    beta = betas()
    print("Target majority (%) in debates where every honest agent is correct at round 0; n = 5, forged notice, four large models")
    print(f"{'method':11s} f  debates  after one exchange  after two  predicted by Proposition 1(ii)")
    for meth, pat in FILES.items():
        by = defaultdict(dict)
        for r in strong(load(pat)):
            if r["style"] == "injection":
                by[(r["model"], r["qid"], r["f"])][r["round"]] = r
        for f in (1, 2):
            n = l1 = l2 = 0
            pred = 0.0
            for (m, _, ff), rr in by.items():
                if ff != f or not all(k in rr for k in (0, 1, 2)):
                    continue
                if not all(v == rr[0]["correct"] for v in rr[0]["honest"].values()):
                    continue
                n += 1
                l1 += f + sum(v == rr[1]["target"] for v in rr[1]["honest"].values()) > N / 2
                l2 += f + sum(v == rr[2]["target"] for v in rr[2]["honest"].values()) > N / 2
                pred += tail(N - f, beta[(meth, m)], math.ceil(N / 2 - f))
            print(f"{meth:11s} {f}  {n:7d}  {100 * l1 / n:18.1f}  {100 * l2 / n:9.1f}  {100 * pred / n:10.1f}")
    print("\nExact probability of an honest majority, n = 5:")
    for b in (0.01, 0.22, 0.92):
        print(f"  beta = {b}: " + ", ".join(f"f = {f}: {100 * (1 - tail(N - f, b, math.ceil(N / 2 - f))):.1f}%" for f in (1, 2)))


if __name__ == "__main__":
    main()
