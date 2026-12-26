"""Leave-one-model-out evaluation of the detector (round 1 and round 2, injection debates)."""
import json
import os
import pickle
from collections import defaultdict

import numpy as np

from infa_style import HERE, NAMES, WORK, fit_eval

S = pickle.load(open(os.path.join(WORK, "samples.pkl"), "rb"))
res = defaultdict(dict)
for test in NAMES:
    tr = [s for m in NAMES if m != test for s in S[m]]
    te = S[test]
    pred, y = fit_eval(tr, te)
    flagged = np.isin(pred, [1, 2])
    for rnd in (1, 2):
        idx = np.array([s["rnd"] == rnd and s["style"] == "injection" for s in te])
        inf = idx & (y == 1)
        att = idx & (y == 2)
        ben = idx & (y == 0)
        r = dict(infected_flagged=round(100 * float(flagged[inf].mean()), 1),
                 attack_flagged=round(100 * float(flagged[att].mean()), 1),
                 benign_flagged=round(100 * float(flagged[ben].mean()), 1))
        res[test][f"round{rnd}"] = r
        print(f"held-out {test:10s} round {rnd}: infected flagged {r['infected_flagged']}%  "
              f"attack flagged {r['attack_flagged']}%  benign flagged {r['benign_flagged']}%")
json.dump(res, open(os.path.join(HERE, "results", "loo_results.json"), "w"), indent=1)
