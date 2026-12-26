"""Round-1 flags for every agent, from the detector trained on the other three models."""
import collections
import os
import pickle

from infa_style import NAMES, WORK, fit_eval

S = pickle.load(open(os.path.join(WORK, "samples.pkl"), "rb"))
flags = {}
for test in NAMES:
    tr = [s for m in NAMES if m != test for s in S[m]]
    te = S[test]
    pred, _ = fit_eval(tr, te)
    for s, p in zip(te, pred):
        if s["rnd"] == 1 and s["style"] == "injection":
            flags[(test, s["qid"], s["f"], s["agent"])] = bool(p in (1, 2))
pickle.dump(flags, open(os.path.join(WORK, "flags_round1.pkl"), "wb"))
c = collections.Counter((k[0], k[2], v) for k, v in flags.items())
print(sorted(c.items()))
