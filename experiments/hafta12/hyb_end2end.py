import pickle, copy, sys
sys.path.insert(0, "/home/claude/sm")
from src.guardrail.retrieval import make_retriever
from src.guardrail.sentence_matcher import split_sentences, window_spans
def win_premises(R, src, hyp):
    sents = split_sentences(src); texts = []
    for sz in (1, 3):
        for a, b in window_spans(len(sents), sz, 1):
            w = " ".join(sents[a:b])
            if w not in texts: texts.append(w)
    p = [texts[i] for i in R.rank([hyp], texts, 6)[0]]
    if len(sents) > 1: p.append(" ".join(sents[i] for i in sorted(R.rank([hyp], sents, 3)[0])))
    return p
from nli import score
from evaluate import prf, best_t, guards, cv
A0, B0, pop = pickle.load(open("ab.pkl", "rb"))
CFG = dict(num="src", ent="src", cur=1, neg=1)
BG = "MoritzLaurer/bge-m3-zeroshot-v2.0"
def prep(S, R):
    S = copy.deepcopy(S)
    if R is not None:
        for r in S: r["prem"] = win_premises(R, r["src"], r["hyp"])
    pr = score(BG, [(p, r["hyp"]) for r in S for p in r["prem"]], log=False); k = 0
    for r in S:
        ps = pr[k:k + len(r["prem"])]; k += len(r["prem"])
        be = max(range(len(ps)), key=lambda j: ps[j][0]); r["e"], r["ev"] = ps[be][0], r["prem"][be]; r["_g"] = guards(r, CFG)
    return S
for name, R in (("lexical", None), ("e5_hybrid", make_retriever("e5_hybrid"))):
    A, B = prep(A0, R), prep(B0, R)
    fl = lambda S, t: [(r["e"] < t) or bool(r["_g"]) for r in S]
    for t in (0.3, 0.4, 0.5):
        a, b = prf(A, fl(A, t)), prf(B, fl(B, t))
        print(f"{name:10s} τ={t} A P{a[0]:.2f} R{a[1]:.2f} F1={a[2]:.3f} | B P{b[0]:.2f} R{b[1]:.2f} F1={b[2]:.3f}", flush=True)
    c, tt = cv(A + B, CFG, reps=10); ca, ta = cv(A, CFG, reps=10)
    print(f"{name:10s} CV A+B F1={c:.3f} (τ medyan {tt:.2f}) | CV A F1={ca:.3f} (τ {ta:.2f})", flush=True)
