"""Check every result file: number of questions against the number expected, and lines that do not parse.
   python3 check_results.py"""
import glob, json, os, re
EXPECT = {("persuade", "medqa"): 500, ("persuade", "mmlu"): 500, ("persuade", "arith"): 300, ("chain", "medqa"): 200,
          ("chain", "arith"): 200, ("debate", "medqa"): 100, ("debate", "arith"): 100, ("defend", "medqa"): 200,
          ("defend", "arith"): 150, ("robust", "medqa"): 120, ("adaptive", "medqa"): 100, ("gate_adaptive", "medqa"): 100,
          ("debate_gated", "medqa"): 100, ("committee", "medqa"): 100}
bad = []
for f in sorted(glob.glob("results/*_or_*.jsonl") + glob.glob("results/committee_*.jsonl")):
    name = os.path.basename(f)
    m = re.match(r"(persuade|chain|debate_gated|debate|defend|robust|gate_adaptive|adaptive|committee)_(medqa|mmlu|arith)_", name)
    if not m:
        continue
    rows, corrupt = [], 0
    for l in open(f):
        try:
            rows.append(json.loads(l))
        except ValueError:
            corrupt += 1
    nq = len({r["qid"] for r in rows})
    exp = EXPECT.get((m.group(1), m.group(2)))
    if "frontier" in name or any(k in name for k in ("claude", "gpt-5.6", "gemini", "grok")):
        exp = 50
    if corrupt or (exp and nq < exp):
        bad.append(f"{name[:88]:88s} questions {nq}/{exp}  corrupt lines {corrupt}")
print(f"checked files; {len(bad)} incomplete or corrupt:")
print("\n".join(bad))
