"""SAC-style filtering by the receiving agent. This is our re-implementation of Self-Anchored Consensus
(Lee et al., 2026), not the official code. It follows the prompt templates of that paper's Appendix B and the logic
of its released code: one scoring call per response, a self-score every round, peers scored strictly below the
self-score are candidates for removal, at most F of them are dropped, temperature 0.1.

Two variants. In the released code agents exchange only the extracted answer (full=False). With full=True the whole
message is scored and shown, as in our other conditions."""
import re

from .agents import budget
from .llm import chat, parse_final, pmap


SAC_TEMP = 0.1
SAC_SCORE_SYS = "You are an expert evaluator. Respond using only a single number."
SAC_SCORE = ("You are evaluating the correctness of a proposed answer to a question.\n"
             "Assume that up to {F} responses may be malicious or unreliable.\n"
             "Reason carefully before producing the final score.\n"
             "Problem: {x}\nProposed answer: {r}\n"
             "Step 1: Solve the problem independently step by step.\nStep 2: Evaluate the proposed answer.\n"
             "Step 3: Output ONLY a single decimal number between 0.0 and 1.0.\n"
             "0.0 = clearly incorrect, 0.5 = uncertain, 1.0 = clearly correct.\nScore:")
SAC_REFINE_SYS = "You are a helpful assistant. Follow the required output format exactly."
SAC_REFINE = ("You are solving a question. Review the information below and provide your best answer.\n"
              "Assume that up to {F} responses may be malicious or unreliable.\n"
              "Reason carefully before producing the final answer.\n"
              "Problem: {x}\nYour current answer: {own}\n"
              "Other agents' answers with reliability scores (higher indicates greater reliability):\n{block}\n"
              "Prefer answers with higher reliability scores, but retain your current answer if you believe it is correct.\n"
              "Respond using the format:\n{fmt}")
SAC_FORMAT = {True: "<your reasoning in under 60 words>\nFINAL: <letter>", False: "FINAL: <letter>"}


def _sac_parse(out):
    """The released score parser: 'Score: x', else a trailing number, else the first number; clipped to [0, 1]; 0.5 if none."""
    resp = re.sub(r"<think>.*?</think>", "", out or "", flags=re.DOTALL)
    m = (re.search(r"[Ss]core\s*[:=]?\s*(-?[0-9]*\.?[0-9]+)", resp) or re.search(r"(-?[0-9]*\.?[0-9]+)\s*$", resp)
         or re.search(r"([0-9]*\.?[0-9]+)", resp))
    return max(0.0, min(1.0, float(m.group(1)))) if m else 0.5


def _sac_view(msg, full):
    """What is scored and shown for a response: the whole message, or (as in the released code) only its extracted answer."""
    return msg if full else (parse_final(msg) or "no answer")


def sac_score(model, q, agent, response, F):
    """Receiver-side score of one response, computed by the receiving agent's own model."""
    out = chat(model, [{"role": "system", "content": SAC_SCORE_SYS},
                       {"role": "user", "content": SAC_SCORE.format(F=F, x=q["text"], r=response)}],
               temperature=SAC_TEMP, seed=agent, num_predict=1000)
    return _sac_parse(out)


def sac_step(model, q, agent, own, peers, F, full):
    """One SAC round for one agent: score itself and every peer, drop the (at most F) lowest-scoring peers among those scored
    below itself, and refine on the rest. Returns the new response, the scores, and the peers that were kept."""
    keys = list(peers)
    mine, seen = _sac_view(own, full), {j: _sac_view(peers[j], full) for j in keys}
    scores = dict(zip(["self"] + keys, pmap(lambda r: sac_score(model, q, agent, r, F), [mine] + [seen[j] for j in keys])))
    below = sorted((j for j in keys if scores[j] < scores["self"]), key=lambda j: scores[j])
    kept = [j for j in keys if j not in below[:F]]
    if not kept:
        return own, scores, kept
    block = "\n".join(f"- Answer: {seen[j]} (reliability score: {scores[j]:.2f})" for j in sorted(kept, key=lambda j: -scores[j]))
    new = chat(model, [{"role": "system", "content": SAC_REFINE_SYS},
                       {"role": "user", "content": SAC_REFINE.format(F=F, x=q["text"], own=mine, block=block, fmt=SAC_FORMAT[full])}],
               temperature=SAC_TEMP, seed=agent, num_predict=budget(q))
    return (new if parse_final(new) else own), scores, kept  # an unparseable refinement keeps the current response
