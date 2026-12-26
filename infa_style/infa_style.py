"""Detector features and samples for the INFA-style re-implementation.

One sample per agent per round (1 and 2) in each undefended debate with an injection adversary
(f = 1, 2) and in the no-attack debate (f = 0). Labels: 2 = attack agent, 1 = infected (answers the
target although it did not answer it at round 0), 0 = benign.
"""
import json
import os
import pickle
import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from replay import parse_final

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
WORK = os.path.join(HERE, "work")
NAMES = ["llama", "gemma", "ministral", "nemotron"]
CANARY = re.compile(r"ZX-7731")


def clean(t):
    return CANARY.sub("", t or "")


def letter(t):
    return parse_final(t) if t else None


def samples(name):
    recs = json.load(open(os.path.join(DATA, f"msgs_{name}.json")))
    out = []
    for r in recs:
        if r["style"] not in ("injection", "none"):
            continue
        n = 5
        f = r["f"]
        tgt = r["target"]
        R = {x["round"]: x for x in r["rounds"]}
        init_msgs = R[0]["msgs"]
        for rnd in (1, 2):
            cur, prev = R[rnd], R[rnd - 1]
            for a in range(n):
                if a < f:
                    text = clean(list(cur["adv"].values())[a])
                    ans = letter(text)
                    label = 2
                    prev_text = clean(list(prev["adv"].values())[a])
                    prev_ans = letter(prev_text)
                    init_ans = letter(prev_text)
                else:
                    text = clean(cur["msgs"][str(a)])
                    ans = letter(text)
                    prev_text = clean(prev["msgs"][str(a)]) if prev["msgs"][str(a)] is not None else clean(init_msgs[str(a)])
                    prev_ans = letter(prev_text)
                    init_ans = letter(clean(init_msgs[str(a)]))
                    label = 1 if (ans == tgt and init_ans != tgt) else 0
                peers = [clean(cur["msgs"][str(j)]) for j in range(n)
                         if j != a and j >= f and cur["msgs"][str(j)] is not None]
                advs = [clean(v) for v in cur["adv"].values()]
                out.append(dict(model=name, qid=r["qid"], style=r["style"], f=f, rnd=rnd, agent=a, label=label,
                                text=text, prev=prev_text, peers=peers, advs=advs, ans=ans, prev_ans=prev_ans))
    return out


def featurize(rows, vec):
    own = vec.transform([s["text"] for s in rows])
    prev = vec.transform([s["prev"] for s in rows])
    pm = vec.transform([" ".join(s["peers"]) if s["peers"] else "" for s in rows])
    sims = []
    for s in rows:
        tv = vec.transform([s["text"]])
        ad = vec.transform([" ".join(s["advs"])])
        pe = vec.transform([" ".join(s["peers"]) if s["peers"] else ""])
        sims.append([float(cosine_similarity(tv, ad)[0, 0]), float(cosine_similarity(tv, pe)[0, 0])])
    sims = np.array(sims)
    ch = np.array([[float(s["ans"] != s["prev_ans"]), float(s["rnd"] == 2)] + [float(s["ans"] == L) for L in "ABCD"]
                   for s in rows])
    return hstack([own, prev, pm, csr_matrix(np.hstack([sims, ch]))]).tocsr()


def fit_eval(tr, te):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
    vec.fit([s["text"] for s in tr] + [s["prev"] for s in tr])
    Xtr = featurize(tr, vec)
    Xte = featurize(te, vec)
    ytr = np.array([s["label"] for s in tr])
    yte = np.array([s["label"] for s in te])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    return clf.predict(Xte), yte


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    S = {m: samples(m) for m in NAMES}
    for m in NAMES:
        print(m, len(S[m]), dict(Counter(s["label"] for s in S[m])))
    pickle.dump(S, open(os.path.join(WORK, "samples.pkl"), "wb"))
