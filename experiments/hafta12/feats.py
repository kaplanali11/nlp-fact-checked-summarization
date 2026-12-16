import sys
from data import load
from nli import score

def features(rows, model):
    pairs = [(p, r["hyp"]) for r in rows for p in r["prem"]]
    pr = score(model, pairs); k = 0
    for r in rows:
        ps = pr[k:k + len(r["prem"])]; k += len(r["prem"])
        be = max(range(len(ps)), key=lambda j: ps[j][0]); bc = max(range(len(ps)), key=lambda j: ps[j][2])
        r["e"], r["c"], r["ev"], r["probs"] = ps[be][0], ps[bc][2], r["prem"][be], ps
    return rows
