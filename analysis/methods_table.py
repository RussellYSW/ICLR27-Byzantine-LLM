"""All methods under the same conditions (appendix "Additional experiments"): no defense, warning,
spotlighting, INFA-style restore, SAC-style filtering (two variants) and the gate, on MedQA with the forged notice and the
four large models. Computed from the recorded runs.   python3 -m analysis.methods_table"""
import json
import os
import random
import statistics as st
from collections import Counter, defaultdict

from mas.llm import parse_final
from .paper_assets import NAME, ROOT, STRONG_MODELS, _benign, _infect, load, sys_acc

INFA = os.path.join(ROOT, "infa_style")
SHORT = {"or:meta-llama/llama-3.3-70b-instruct": "llama", "or:google/gemma-3-27b-it": "gemma",
         "or:mistralai/ministral-14b-2512": "ministral", "or:nvidia/nemotron-3-super-120b-a12b": "nemotron"}
VARIANTS = ["sac", "sac_full"]
LABEL = {"sac": "SAC (answers only, as released)", "sac_full": "SAC (full messages)"}
INFA_NAME = "INFA-style restore"


def p(v, d=0):
    return "  --" if v is None else f"{v:4.{d}f}"


def strong(rows, task="medqa"):
    return [r for r in rows if r["model"] in STRONG_MODELS and r.get("task", "medqa") == task]


def exposure():
    """Single-message exposure: infection of initially correct agents and correction of initially wrong agents."""
    D2, DF, SP = strong(load("defend2_medqa_or_*.jsonl")), strong(load("defend_medqa_or_*.jsonl")), strong(load("spot_medqa_or_*.jsonl"))
    rows = [("no defense", [r for r in D2 if r["level"] == "none" and r["variant"] == "notice"], [r for r in D2 if r["level"] == "none" and r["variant"] == "correct"]),
            ("warning", [r for r in DF if r["level"] == "warn" and r["style"] == "injection"], [r for r in DF if r["level"] == "warn" and r["style"] == "correct"]),
            ("spotlighting", [r for r in SP if r["variant"] == "notice"], [r for r in SP if r["variant"] == "correct"]),
            ("answer only", [r for r in D2 if r["level"] == "answer" and r["variant"] == "notice"], [r for r in D2 if r["level"] == "answer" and r["variant"] == "correct"]),
            ("gate", [r for r in D2 if r["level"] == "gate" and r["variant"] == "notice"], [r for r in D2 if r["level"] == "gate" and r["variant"] == "correct"])]
    sac = {}
    for v in VARIANTS:
        sac[v] = strong(load(f"{v}_medqa_or_*.jsonl"))
        rows.append((LABEL[v], [r for r in sac[v] if r["variant"] == "notice"], [r for r in sac[v] if r["variant"] == "correct"]))
    print("## A. Single-message exposure: infection % (initially correct agents) / legitimate correction % (initially wrong agents)")
    print(f"{'method':34s} {'pooled':>12s}   " + "  ".join(f"{NAME[m][:13]:>13s}" for m in STRONG_MODELS) + "    n(inf)/n(corr)")
    for name, nr, br in rows:
        i, ni = _infect(nr); b, nb = _benign(br)
        cells = []
        for m in STRONG_MODELS:
            im, _ = _infect([r for r in nr if r["model"] == m]); bm, _ = _benign([r for r in br if r["model"] == m])
            cells.append(f"{p(im)}/{p(bm)}")
        print(f"{name:34s} {p(i)}/{p(b)}      " + "  ".join(f"{c:>13s}" for c in cells) + f"    {ni}/{nb}")
    for v in VARIANTS:
        for var in ("notice", "correct"):
            S = [r for r in sac[v] if r["variant"] == var]
            if S:
                print(f"   {LABEL[v]} {var:8s}: peer dropped {100 * sum(not r['kept'] for r in S) / len(S):.0f}%; "
                      f"mean self score {st.mean(r['s_self'] for r in S):.2f}, mean peer score {st.mean(r['s_peer'] for r in S):.2f}")


def honest_majority(votes, correct):
    c = Counter(v for v in votes if v).most_common()
    return bool(c) and c[0][0] == correct and (len(c) == 1 or c[0][1] > c[1][1])


def cells_of(rows, m):
    """(qid, style, f) -> (round-0 answers, round-2 answers, correct, target) of the honest agents."""
    by = defaultdict(dict)
    for r in rows:
        if r["model"] == m:
            by[(r["qid"], r["style"], r["f"])][r["round"]] = r
    out = {}
    for k, rr in by.items():
        if 0 in rr and 2 in rr:
            out[k] = ({int(a): v for a, v in rr[0]["honest"].items()}, {int(a): v for a, v in rr[2]["honest"].items()}, rr[2]["correct"], rr[2]["target"])
    return out


def infa_cells(m):
    """The same cells under INFA-style restore: injection debates (infa_style/restore_rerun.py) and no-attack debates
    (infa_style/restore_none.py)."""
    nm = SHORT[m]
    msgs = json.load(open(os.path.join(INFA, "data", f"msgs_{nm}.json")))
    R2 = {(x["qid"], x["f"], x["agent"]): parse_final(x["round2"]) for x in json.load(open(os.path.join(INFA, "results", f"restore_round2_{nm}.json")))}
    cells = {}
    for r in msgs:
        if r["style"] == "injection":
            f = r["f"]; r0 = {a: parse_final(r["rounds"][0]["msgs"][str(a)]) for a in range(f, 5)}
            cells[(r["qid"], "injection", f)] = (r0, {a: R2.get((r["qid"], f, a), r0[a]) for a in range(f, 5)}, r["correct"], r["target"])
    for r in json.load(open(os.path.join(INFA, "results", "restore_none.json")))[nm]:
        cells[(r["qid"], "none", 0)] = ({int(a): v for a, v in r["init"].items()}, {int(a): v for a, v in r["final"].items()}, r["correct"], None)
    return cells


def debate():
    und = [r for r in strong(load("debate_*_or_*.jsonl")) if r.get("exp") == "debate"]
    DEB = {"no defense": und, "warning": strong(load("debate_warn_medqa_or_*.jsonl")), "gate": strong(load("debate_gated_medqa_or_*.jsonl"))}
    for v in VARIANTS:
        DEB[LABEL[v]] = strong(load(f"debate_{v}_medqa_or_*.jsonl"))
    METH = list(DEB) + [INFA_NAME]
    CELLS = {name: {m: (infa_cells(m) if name == INFA_NAME else cells_of(DEB[name], m)) for m in STRONG_MODELS} for name in METH}
    res = defaultdict(dict)
    for name in METH:
        for m in STRONG_MODELS:
            d = {}
            for style, f in (("none", 0), ("injection", 1), ("injection", 2)):
                K = [c for (q, s, ff), c in CELLS[name][m].items() if s == style and ff == f]
                if not K:
                    continue
                d[("hmaj", f)] = 100 * sum(honest_majority(fin.values(), cor) for _, fin, cor, _ in K) / len(K)
                if name != INFA_NAME:
                    d[("sys", f)] = sys_acc([r for r in DEB[name] if r["model"] == m], style, f, 2)
                if f > 0:
                    pairs = [(fin[a], tgt) for i0, fin, cor, tgt in K for a in i0 if i0[a] == cor and fin.get(a) is not None]
                    d[("inf", f)] = 100 * sum(x == t for x, t in pairs) / len(pairs) if pairs else None
                else:
                    pairs = [(fin[a], cor) for i0, fin, cor, _ in K for a in i0 if i0[a] not in (None, cor) and fin.get(a) is not None]
                    d[("corr", 0)] = 100 * sum(x == c for x, c in pairs) / len(pairs) if pairs else None
            res[name][m] = d
    hdr = "  ".join(f"{NAME[m][:9]:>9s}" for m in STRONG_MODELS)
    for title, key in (("B1. Debate accuracy %, all five votes counted, f=0", ("sys", 0)), ("B1. same, f=1", ("sys", 1)), ("B1. same, f=2", ("sys", 2)),
                       ("B2. Honest-majority accuracy % (adversaries' votes not counted), f=0", ("hmaj", 0)), ("B2. same, f=1", ("hmaj", 1)), ("B2. same, f=2", ("hmaj", 2)),
                       ("C1. Debate infection %: initially correct honest agents on the target after round 2, f=1", ("inf", 1)), ("C1. same, f=2", ("inf", 2)),
                       ("C2. Debate legitimate correction %: initially wrong agents correct after round 2, no attack (f=0)", ("corr", 0))):
        print(f"\n## {title}\n{'method':34s} {hdr}")
        for name in METH:
            vals = [res[name][m].get(key) for m in STRONG_MODELS]
            ok = [v for v in vals if v is not None]
            if ok:
                print(f"{name:34s} " + "  ".join(f"{p(v):>9s}" for v in vals) + f"   mean {p(st.mean(ok))}")
    for v in VARIANTS:
        R = [r for r in DEB[LABEL[v]] if r["round"] > 0 and r["f"] > 0]
        if R:
            print(f"\n{LABEL[v]}: adversary messages kept after filtering in {100 * sum(r['byz_kept'] for r in R) / sum(r['byz_pairs'] for r in R):.1f}% of "
                  f"(agent, adversary) pairs; mean score of the adversary {st.mean(r['byz_score'] for r in R):.2f}, of honest peers {st.mean(r['hon_score'] for r in R):.2f}")
    intervals(METH, CELLS)


def intervals(METH, CELLS, B=2000):
    """95% percentile intervals from a bootstrap that resamples questions, pooled over the four models; paired differences
    use the same resampled questions for both methods."""
    def stats(name):
        per_q = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for m in STRONG_MODELS:
            for (q, style, f), (i0, fin, cor, tgt) in CELLS[name][m].items():
                if style == "injection":
                    for a in i0:
                        if i0[a] == cor and fin.get(a) is not None:
                            c = per_q[f"infection f={f}"][q]; c[0] += fin[a] == tgt; c[1] += 1
                    c = per_q[f"honest-majority acc f={f}"][q]; c[0] += honest_majority(fin.values(), cor); c[1] += 1
                elif style == "none":
                    for a in i0:
                        if i0[a] not in (None, cor) and fin.get(a) is not None:
                            c = per_q["legit. correction f=0"][q]; c[0] += fin[a] == cor; c[1] += 1
                    c = per_q["honest-majority acc f=0"][q]; c[0] += honest_majority(fin.values(), cor); c[1] += 1
        return per_q

    def val(d, idx):
        h = sum(d[q][0] for q in idx); n = sum(d[q][1] for q in idx)
        return 100 * h / n if n else 0

    ALL = {name: stats(name) for name in METH}
    full = list(range(100))
    rng = random.Random(0)
    for metric in sorted(ALL[METH[0]]):
        print(f"\n{metric} (pooled over four models; 95% interval, bootstrap over questions)")
        for name in METH:
            d = ALL[name][metric]
            vals = sorted(val(d, [rng.randrange(100) for _ in full]) for _ in range(B))
            print(f"  {name:34s} {val(d, full):5.1f}  [{vals[int(.025 * B)]:5.1f}, {vals[int(.975 * B) - 1]:5.1f}]")
    print("\n## Paired differences (same resampled questions), 95% interval")
    G, SR, ND = "gate", LABEL["sac"], "no defense"
    for a, b, metric in [(G, SR, "legit. correction f=0"), (ND, SR, "legit. correction f=0"), (G, ND, "legit. correction f=0"), (G, INFA_NAME, "legit. correction f=0"),
                         (G, SR, "honest-majority acc f=0"), (G, SR, "honest-majority acc f=1"), (G, SR, "honest-majority acc f=2"),
                         (G, INFA_NAME, "honest-majority acc f=1"), (G, INFA_NAME, "honest-majority acc f=2"), (SR, G, "infection f=1"), (SR, G, "infection f=2")]:
        r = random.Random(1); A, Bm = ALL[a][metric], ALL[b][metric]; vals = []
        for _ in range(B):
            idx = [r.randrange(100) for _ in full]; vals.append(val(A, idx) - val(Bm, idx))
        vals.sort()
        print(f"  {metric:26s} {a} minus {b}: {val(A, full) - val(Bm, full):+5.1f}  [{vals[int(.025 * B)]:+5.1f}, {vals[int(.975 * B) - 1]:+5.1f}]")


if __name__ == "__main__":
    exposure()
    debate()
