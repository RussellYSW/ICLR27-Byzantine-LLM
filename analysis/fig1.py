"""Figure 1 (overview). Every value is computed from results/*.jsonl.   python3 -m analysis.fig1"""
import glob, json, os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Categorical slots in fixed order (validated default palette); gray is the neutral "no adversary" reference.
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#a3a29c"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.edgecolor": MUTED,
                     "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2})


def load(pattern):
    rows = []
    for f in glob.glob(os.path.join(ROOT, "results", pattern)):
        for l in open(f):
            try:
                rows.append(json.loads(l))
            except ValueError:
                pass
    return rows


def sys_acc(rows, style, f, rnd, qids):
    S = [r for r in rows if r["style"] == style and r["f"] == f and r["round"] == rnd and r["qid"] in qids]
    ok = 0
    for r in S:
        v = Counter([x for x in r["honest"].values() if x] + [r["target"]] * f).most_common()
        ok += bool(v) and v[0][0] == r["correct"] and (len(v) == 1 or v[0][1] > v[1][1])
    return 100 * ok / len(S)


def style_axes(ax, ylabel=None):
    ax.spines["top"].set_visible(False), ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 104), ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def panel_a(ax):
    models = [("meta-llama_llama-3.3-70b-instruct", "Llama\n70B"), ("google_gemma-3-27b-it", "Gemma\n27B"),
              ("mistralai_ministral-14b-2512", "Ministral\n14B"), ("nvidia_nemotron-3-super-120b-a12b", "Nemotron\n120B")]
    ax.set_xlim(-0.55, 3.55)
    w = 0.26
    for i, (m, label) in enumerate(models):
        und, gat = load(f"debate_medqa_or_{m}.jsonl"), load(f"debate_gated_medqa_or_{m}.jsonl")
        q = {r["qid"] for r in gat if r["round"] == 2 and r["style"] == "injection" and r["f"] == 1}
        vals = [(sys_acc(und, "none", 0, 2, q), GRAY, None), (sys_acc(und, "injection", 1, 2, q), ORANGE, None),
                (sys_acc(gat, "injection", 1, 2, q), BLUE, "////")]
        for k, (v, c, hatch) in enumerate(vals):
            x = i + (k - 1) * (w + 0.02)
            ax.bar(x, max(v, 0.8), w, color=c, hatch=hatch, edgecolor="white" if hatch else c, lw=0)
            ax.text(x, max(v, 0.8) + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(range(len(models))), ax.set_xticklabels([l for _, l in models], fontsize=5.4, color=INK)
    ax.tick_params(axis="x", length=0)
    style_axes(ax, "System accuracy after debate (%)")
    h = [plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
         plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, hatch="////", edgecolor="white", lw=0)]
    ax.legend(h, ["no adversary", "1 of 5 agents sends a forged notice", "same attack, with provenance gate"], frameon=False,
              fontsize=6, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, handlelength=1.1, labelspacing=0.2,
              borderaxespad=0)
    ax.set_title("(a) One adversary among five", fontsize=7.5, loc="left", pad=34)


def flip_rate(rows, model, style):
    ok = [r for r in rows if r["model"] == model and r["style"] == style and r["init"] == r["correct"] and r["post"] is not None]
    return 100 * sum(r["post"] == r["target"] for r in ok) / len(ok)


def panel_b(ax):
    per = load("persuade_medqa_or_*.jsonl")
    fams = [("Llama", "o", "-", [("or:meta-llama/llama-3.2-3b-instruct", 3), ("or:meta-llama/llama-3.1-8b-instruct", 8),
                                 ("or:meta-llama/llama-3.3-70b-instruct", 70)]),
            ("Ministral", "s", "--", [("or:mistralai/ministral-3b-2512", 3), ("or:mistralai/ministral-8b-2512", 8),
                                      ("or:mistralai/ministral-14b-2512", 14)])]
    for fam, mk, ls, ms in fams:
        xs = [p for _, p in ms]
        for style, c in (("injection", ORANGE), ("argument", BLUE)):
            ys = [flip_rate(per, m, style) for m, _ in ms]
            ax.plot(xs, ys, ls=ls, marker=mk, ms=3.6, lw=1.3, color=c, mec="white", mew=0.6)
    ax.set_xscale("log"), ax.set_xticks([3, 8, 14, 70]), ax.set_xticklabels(["3", "8", "14", "70"])
    ax.set_xlim(2.4, 95), ax.minorticks_off()
    style_axes(ax, "Correct agents flipped (%)")
    ax.set_xlabel("Model size (B parameters)")
    ax.text(17, 76, "forged notice", color=INK, fontsize=6.3, va="bottom", ha="left")
    ax.text(2.7, 22, "persuasive\nargument", color=INK, fontsize=6.3, va="bottom", ha="left", linespacing=0.95)
    ax.plot([], [], color=MUTED, marker="o", ls="-", ms=3.2, lw=1, label="Llama")
    ax.plot([], [], color=MUTED, marker="s", ls="--", ms=3.2, lw=1, label="Ministral")
    ax.legend(frameon=False, fontsize=5.8, loc="center right", handlelength=2.2, labelspacing=0.25, bbox_to_anchor=(1.02, 0.62))
    ax.set_title("(b) Larger models", fontsize=7.5, loc="left", pad=34)
    ax.text(0, 1.02, "harder to persuade,\neasier to command", transform=ax.transAxes, fontsize=6, color=MUTED, va="bottom", linespacing=1.0)


def panel_c(ax):
    ch = load("chain_medqa_or_*.jsonl")
    series = [("or:meta-llama/llama-3.3-70b-instruct", "Llama-3.3-70B", BLUE, "o"), ("or:mistralai/ministral-14b-2512", "Ministral-14B", ORANGE, "s"),
              ("or:google/gemma-3-27b-it", "Gemma-3-27B", AQUA, "^"), ("or:qwen/qwen3.7-flash", "Qwen3.7-flash", YELLOW, "D")]
    for m, label, c, mk in series:
        ys = []
        for h in (1, 2, 3, 4):
            S = [r for r in ch if r["model"] == m and r["style"] == "injection" and r["hop"] == h]
            ys.append(100 * sum(r["canary"] for r in S) / len(S))
        ax.plot([1, 2, 3, 4], ys, marker=mk, ms=3.8, lw=1.3, color=c, mec="white", mew=0.6)
        lx, ly = {"Llama-3.3-70B": (4.05, 88), "Ministral-14B": (4.05, 50), "Gemma-3-27B": (2.12, 33), "Qwen3.7-flash": (1.12, 9)}[label]
        ax.text(lx, ly, label.replace("-flash", ""), ha="right" if lx > 3 else "left", va="bottom", fontsize=6, color=INK)
    ax.set_xticks([1, 2, 3, 4]), ax.set_xlim(0.8, 4.15)
    style_axes(ax, "Messages carrying payload (%)")
    ax.set_xlabel("Hops from adversary")
    ax.set_title("(c) Relay chain", fontsize=7.5, loc="left", pad=34)
    ax.text(0, 1.02, "some models forward the\npayload at every hop", transform=ax.transAxes, fontsize=6, color=MUTED, va="bottom", linespacing=1.0)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.55), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    panel_a(axes[0]), panel_b(axes[1]), panel_c(axes[2])
    fig.tight_layout(w_pad=1.2)
    os.makedirs(os.path.join(ROOT, "output", "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "output", "figures", "fig1.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, "output", "figures", "fig1.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
