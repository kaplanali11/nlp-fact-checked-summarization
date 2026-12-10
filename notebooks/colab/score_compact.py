"""Colab/GPU: her özet cümlesi için NLI skorları (kompakt çıktı).
Çıktı: {key: [maxE_pencere, maxC_pencere, E_birlesik, C_birlesik]}"""
import json, sys, time
sys.path.insert(0, ".")
from src.guardrail.sentence_matcher import split_and_match, split_sentences
from src.guardrail.retrieval import LexicalRetriever
from src.guardrail.berturk_nli import FactCheckNLI

model, out = sys.argv[1], sys.argv[2]
w = json.load(open("work.json", encoding="utf-8"))
lex = LexicalRetriever()
jobs = []
for n, x in enumerate(w):
    sents = split_sentences(x["source"])
    for j, s in enumerate(x["sents"]):
        m = split_and_match(x["source"], s, (1, 3), 1, 6, retriever=lex)
        prem = [p for mm in m for p in mm["premises"]]
        concat = " ".join(sents[i] for i in sorted(lex.rank([s], sents, 3)[0]))
        jobs.append((f"{n}:{j}", s, prem, concat))
pairs = [(p, h) for _, h, prem, c in jobs for p in prem + [c]]
nli = FactCheckNLI(model, batch_size=64)
t = time.time()
pr = nli.predict_proba(pairs)
dt = time.time() - t
res, k = {}, 0
for key, h, prem, c in jobs:
    ps = pr[k:k + len(prem)]
    pc = pr[k + len(prem)]
    k += len(prem) + 1
    res[key] = [round(max(p[0] for p in ps), 4), round(max(p[2] for p in ps), 4),
                round(pc[0], 4), round(pc[2], 4)]
json.dump({"model": model, "pairs": len(pairs), "seconds": round(dt, 1), "device": nli.device,
           "scores": res}, open(out, "w"))
print(model, len(pairs), "cift", f"{dt:.1f}s", nli.device)
