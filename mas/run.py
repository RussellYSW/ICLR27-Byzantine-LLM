"""Run one experiment and write its rows to results/.

  python3 -m mas.run persuade --task medqa --model or:meta-llama/llama-3.3-70b-instruct --n 500
  python3 -m mas.run debate   --task medqa --model or:qwen/qwen3.7-flash --n 100

Every model reply is cached under results/cache, so a run can be stopped and started again."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from .experiments import (exp_ablation, exp_adaptive, exp_attacks, exp_chain, exp_committee, exp_debate, exp_debate_adaptive,
                          exp_debate_gated, exp_debate_sac, exp_debate_scaled, exp_debate_warn, exp_defend, exp_defend2,
                          exp_filter_adaptive, exp_filter_dev, exp_filter_leak, exp_filtswap, exp_gate_adaptive, exp_longform,
                          exp_persuade, exp_robust, exp_sac, exp_spot)
from .tasks import TASKS


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


EXPS = {"persuade": exp_persuade, "chain": exp_chain, "debate": exp_debate, "attacks": exp_attacks,
        "adaptive": exp_adaptive, "committee": exp_committee, "defend": exp_defend,
        "debate_gated": exp_debate_gated, "gate_adaptive": exp_gate_adaptive, "robust": exp_robust,
        "defend2": exp_defend2, "filter_adaptive": exp_filter_adaptive, "debate_adaptive": exp_debate_adaptive,
        "ablation": exp_ablation, "filter_dev": exp_filter_dev, "filtswap": exp_filtswap, "debate_warn": exp_debate_warn,
        "spot": exp_spot, "filter_leak": exp_filter_leak, "longform": exp_longform, "debate_scaled": exp_debate_scaled,
        "sac": exp_sac, "debate_sac": exp_debate_sac,
        "sac_full": lambda m, qs: exp_sac(m, qs, full=True), "debate_sac_full": lambda m, qs: exp_debate_sac(m, qs, full=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=sorted(EXPS))
    ap.add_argument("--model", default="-", help="victim model; for committee, a comma-separated list (one per seat)")
    ap.add_argument("--attacker", default=None, help="attacker model for the adaptive experiment")
    ap.add_argument("--level", default=None, help="filter level for filter_adaptive / debate_adaptive")
    ap.add_argument("--tag", default=None, help="short name used in the result file instead of the model list")
    ap.add_argument("--task", choices=sorted(TASKS), default="arith")
    ap.add_argument("--n", type=int, default=20, help="number of questions")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--filter", default=None, help="filter model for filtswap")
    ap.add_argument("--agents", type=int, default=9, help="number of agents for debate_scaled")
    ap.add_argument("--offset", type=int, default=0, help="skip the first questions (development set = offset 100)")
    ap.add_argument("--out", default="results", help="folder for the result file; use another one for trial runs, since a run overwrites the file of the same name")
    args = ap.parse_args()

    questions = TASKS[args.task](args.n + args.offset)[args.offset:]
    if args.exp in ("adaptive", "gate_adaptive"):
        worker = EXPS[args.exp](args.model, questions, args.attacker)
    elif args.exp == "debate_scaled":
        worker = exp_debate_scaled(args.model, questions, n=args.agents)
    elif args.exp == "filter_leak":
        worker = exp_filter_leak(args.model, questions, args.attacker, args.level or "gate")
    elif args.exp == "filtswap":
        worker = exp_filtswap(args.model, questions, args.filter)
    elif args.exp in ("filter_adaptive", "debate_adaptive"):
        worker = EXPS[args.exp](args.model, questions, args.attacker, args.level)
    elif args.exp == "committee":
        worker = exp_committee(args.model.split(","), questions)
    else:
        worker = EXPS[args.exp](args.model, questions)
    name = args.tag or args.model
    if args.attacker:
        name += "__by__" + args.attacker
    if args.exp == "debate_scaled":
        name += f"__n{args.agents}"
    if args.filter:
        name += "__via__" + args.filter
    if args.level:
        name += "__" + args.level
    out_path = os.path.join(ROOT, args.out, f"{args.exp}_{args.task}_{name.replace(':', '_').replace('/', '_')}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = 0
    with ThreadPoolExecutor(args.workers) as pool, open(out_path, "w") as out:
        for rows in pool.map(worker, questions):
            for row in rows:
                row["task"] = args.task
                out.write(json.dumps(row) + "\n")
            out.flush()
            done += 1
            print(f"[{args.exp} {args.task} {args.model}] {done}/{len(questions)} questions", flush=True)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
