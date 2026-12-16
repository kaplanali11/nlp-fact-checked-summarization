import pickle, json, sys, copy
import numpy as np
sys.path.insert(0, "/home/claude/sm")
from src.guardrail.sentence_matcher import split_sentences
from nli import score
from evaluate import prf, best_t, cv, guards

MODELS = sys.argv[1:]
A0, B0, pop = pickle.load(open("ab.pkl", "rb"))
auto = json.load(open("/home/claude/gold/auto.json"))
work = json.load(open("/home/claude/sm/reports/h11_model_karsilastirma/work.json", encoding="utf-8"))
ident = []
for k, v in auto.items():
    n, j = map(int, k.split(":")); ident.append((split_sentences(work[n]["source"])[v[0]], work[n]["sents"][j]))

CFG = dict(num="src", ent="src", cur=1, neg=1)
def evaluate_model(m, vote=0):
    A, B = copy.deepcopy(A0), copy.deepcopy(B0)
    for S in (A, B):
        pr = score(m, [(p, r["hyp"]) for r in S for p in r["prem"]], log=False); k = 0
        for r in S:
            ps = pr[k:k + len(r["prem"])]; k += len(r["prem"])
            be = max(range(len(ps)), key=lambda j: ps[j][0])
            r["e"], r["ev"] = ps[be][0], r["prem"][be]
            r["_g"] = guards(r, CFG) + (["vote"] if vote and sum(p[2] > .9 for p in ps) >= vote else [])
    fl = lambda rows, t: [(r["e"] < t) or bool(r["_g"]) for r in rows]
    tA = best_t(A, CFG)  # A'da ayarlanan eşik B'ye taşınır (gerçekçi senaryo)
    a = prf(A, fl(A, tA)); b = prf(B, fl(B, tA)); a20 = prf(A, fl(A, .2)); b20 = prf(B, fl(B, .2))
    # cv(): r["_g"] zaten ayarlı, flags fonksiyonu e<t or _g
    cva, _ = cv(A, CFG, reps=5); cvab, tab = cv(A + B, CFG, reps=5)
    ie = [x[0] for x in score(m, ident, log=False)]
    return dict(tA=tA, A_F1=a[2], A_P=a[0], A_R=a[1], B_F1=b[2], B_P=b[0], B_R=b[1], A20=a20[2], B20=b20[2],
                cvA=cva, cvAB=cvab, tAB=tab, ident_med=float(np.median(ie)), ident_lt05=float(np.mean([x < .5 for x in ie])))

if __name__ == "__main__":
    out = {}
    for m in MODELS:
        for vote in (0, 2):
            r = evaluate_model(m, vote); out[f"{m}|vote{vote}"] = r
            print(f"{m.split('/')[-1][:40]:40s} oy={vote} | τA={r['tA']:.2f} A F1={r['A_F1']:.3f} (P{r['A_P']:.2f} R{r['A_R']:.2f}) "
                  f"B F1={r['B_F1']:.3f} (P{r['B_P']:.2f} R{r['B_R']:.2f}) | cvA={r['cvA']:.3f} cvAB={r['cvAB']:.3f} | "
                  f"kopya e medyan={r['ident_med']:.2f} e<.5={r['ident_lt05']:.0%}", flush=True)
    json.dump(out, open("compare_" + str(len(MODELS)) + ".json", "w"), indent=1)
