"""Does the vote-share statistic add anything beyond attack class? Baselines, leave-one-model-out prediction and
model-clustered intervals for the 62-system fit (no model calls).   python3 -m analysis.theory_baselines"""
import os
import statistics as st

import numpy as np
from scipy.stats import spearmanr

from . import theory as T
from .paper_assets import DEBATE_INVALID, ROOT, bold_header, load
from . import appendix_extra as X

CLASSES = ["undefended, notice", "undefended, argument", "gated, notice", "adaptive attacker", "adaptive attacker, gated", "mixed committees"]
rng = np.random.default_rng(0)
NUMF = X.num
WTABF = X.wtab  # appendix_extra sets these when it runs as __main__ (separate module copy)


def clusters(pts):
    return [("committee" if p[0] == "mixed committees" else p[1]) for p in pts]


def fit_predict(train, test, kind):
    x = np.array([p[3] / 5 for p in train]); y = np.array([p[4] for p in train])
    xt = np.array([p[3] / 5 for p in test])
    cls = lambda P: np.array([[p[0] == c for c in CLASSES] for p in P], float)
    if kind == "class":
        mu = {c: np.mean([p[4] for p in train if p[0] == c]) if any(p[0] == c for p in train) else y.mean() for c in CLASSES}
        return np.array([mu[p[0]] for p in test])
    if kind == "vote":
        b, a = np.polyfit(x, y, 1)
        return np.clip(a + b * xt, 0, 100)
    if kind == "both":  # class intercepts, one common slope
        A = np.hstack([cls(train), x[:, None]])
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        return np.clip(np.hstack([cls(test), xt[:, None]]) @ w, 0, 100)
    if kind in ("beta", "betaf"):  # honest agents' mean single-message rate, ignoring (beta) or adding (betaf) the number of adversaries
        bf = lambda P: np.array([[(q[3] - q[2]) / (5 - q[2])] + ([q[2]] if kind == "betaf" else []) for q in P])
        A = np.hstack([np.ones((len(train), 1)), bf(train)])
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        return np.clip(np.hstack([np.ones((len(test), 1)), bf(test)]) @ w, 0, 100)
    if kind == "const":
        return np.full(len(test), y.mean())


def lomo(pts, kind):
    cl = np.array(clusters(pts)); pred = np.zeros(len(pts))
    for c in set(cl):
        te = [i for i in range(len(pts)) if cl[i] == c]; tr = [i for i in range(len(pts)) if cl[i] != c]
        pred[te] = fit_predict([pts[i] for i in tr], [pts[i] for i in te], kind)
    return pred


def cluster_boot(pts, fn, B=2000):
    cl = np.array(clusters(pts)); names = sorted(set(cl)); out = []
    for _ in range(B):
        ch = rng.choice(names, len(names))
        idx = [i for c in ch for i in np.where(cl == c)[0]]
        try:
            v = fn([pts[i] for i in idx])
            if v == v:
                out.append(v)
        except Exception:
            pass
    return np.percentile(out, [2.5, 97.5])


def rr(P):
    return float(np.corrcoef([p[3] / 5 for p in P], [p[4] for p in P])[0, 1])


def main():
    per = load("persuade_*_or_*.jsonl")
    deb = [r for r in load("debate_*_or_*.jsonl") if r.get("exp") == "debate" and r["model"] not in DEBATE_INVALID]
    T.macro = lambda *a, **k: None; T.write = lambda *a, **k: None
    pts, _ = T.phase_points(per, [r for r in deb if r["task"] == "medqa"])
    y = np.array([p[4] for p in pts]); x = np.array([p[3] / 5 for p in pts])
    print("n", len(pts), "clusters", len(set(clusters(pts))))
    print("pearson", rr(pts), "spearman", spearmanr(x, y)[0])
    lo, hi = cluster_boot(pts, rr); print("model-cluster boot CI r", lo, hi)
    slo, shi = cluster_boot(pts, lambda P: float(spearmanr([p[3] for p in P], [p[4] for p in P])[0])); print("spearman CI", slo, shi)
    rows = []
    for kind, lab in (("const", "grand mean"), ("class", "attack class only"), ("beta", "single-message rate $\\beta$ only"), ("betaf", "$\\beta$ and number of adversaries $f$"), ("vote", "vote share $(f+\\sum\\beta_i)/n$"), ("both", "class and vote share")):
        pr = lomo(pts, kind)
        mae = float(np.mean(np.abs(pr - y))); rmse = float(np.sqrt(np.mean((pr - y) ** 2))); r2 = 1 - float(np.sum((pr - y) ** 2) / np.sum((y - y.mean()) ** 2))
        side = int(np.sum((pr < 50) == (y < 50)))
        rows.append((kind, lab, mae, rmse, r2, side)); print(lab, "MAE %.1f RMSE %.1f R2 %.2f side %d/%d" % (mae, rmse, r2, side, len(pts)))
    # within class with CIs (cluster boot by model)
    for g in CLASSES:
        S = [p for p in pts if p[0] == g]
        if len(S) > 3:
            print(g, len(S), "r=%.2f" % rr(S), "CI", cluster_boot(S, rr, 1000))
    # majority-side baseline: predict side by class majority side
    side_cls = 0
    for g in CLASSES:
        S = [p for p in pts if p[0] == g]; low = sum(p[4] < 50 for p in S); side_cls += max(low, len(S) - low)
    print("class-majority side", side_cls, "/", len(pts), "; vote-share threshold side", int(sum((p[3] / 5 >= 0.5) == (p[4] < 50) for p in pts)))
    # residual: within-class vote share vs accuracy after removing class means
    res_x = []; res_y = []
    for g in CLASSES:
        S = [p for p in pts if p[0] == g]
        mx = st.mean(p[3] / 5 for p in S); my = st.mean(p[4] for p in S)
        res_x += [p[3] / 5 - mx for p in S]; res_y += [p[4] - my for p in S]
    print("pooled within-class r", float(np.corrcoef(res_x, res_y)[0, 1]))
    def within(P):
        gx, gy = [], []
        for g in CLASSES:
            S = [q for q in P if q[0] == g]
            if len(S) < 2:
                continue
            mx = st.mean(q[3] / 5 for q in S); my = st.mean(q[4] for q in S)
            gx += [q[3] / 5 - mx for q in S]; gy += [q[4] - my for q in S]
        return float(np.corrcoef(gx, gy)[0, 1])
    wlo, whi = cluster_boot(pts, within); print("within CI", wlo, whi)
    NUMF("BaseRLo", f"{abs(hi):.2f}"); NUMF("BaseRHi", f"{abs(lo):.2f}")
    NUMF("BaseSpear", f"{abs(spearmanr(x, y)[0]):.2f}"); NUMF("BaseSpearLo", f"{abs(shi):.2f}"); NUMF("BaseSpearHi", f"{abs(slo):.2f}")
    NUMF("BaseWithinR", f"{abs(within(pts)):.2f}"); NUMF("BaseWithinLo", f"{abs(whi):.2f}"); NUMF("BaseWithinHi", f"{abs(wlo):.2f}")
    NUMF("BaseClusters", str(len(set(clusters(pts)))))
    d = {r[0]: r for r in rows}  # (kind, label, mae, rmse, r2, side)
    for key, kind in (("Vote", "vote"), ("Class", "class"), ("Mean", "const"), ("BetaOnly", "beta"), ("BetaF", "betaf")):
        NUMF("LomoMae" + key, f"{d[kind][2]:.1f}"); NUMF("LomoRTwo" + key, f"{d[kind][4]:.2f}"); NUMF("LomoSide" + key, str(d[kind][5]))
    band = [q for q in pts if 0.4 <= q[3] / 5 <= 0.65]
    NUMF("BandN", str(len(band))); NUMF("BandR", f"{abs(rr(band)):.2f}")
    L = [r"\begin{tabular}{l r r r r}", r"\toprule", r"Predictor of accuracy & MAE (points) & RMSE & $R^2$ & same side of 50\% \\", r"\midrule"]
    for kind, lab, mae, rmse, r2, sd in rows:
        L.append(f"{lab} & {mae:.1f} & {rmse:.1f} & {r2:.2f} & {sd}/{len(pts)} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    WTABF("baselines.tex", L)
    return pts, rows


if __name__ == "__main__":
    main(); X.write_numbers()
