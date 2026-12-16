"""Retriever başına adil karşılaştırma: aynı NLI, aynı kurallar, eşik her retriever için ayrı seçilir.

Her (retriever, cümle) için max_e hesaplanır; kural koruması (sayı/varlık) retriever'dan bağımsızdır.
Karar(τ) = kırmızı  ⇔  max_e < τ  veya  koruma tetiklendi.

Oracle: guardrail'e ALTIN kanıt cümleleri verilir (retrieval mükemmel olsaydı NLI ne yapardı?).
  oracle_gold      : tek öncül = altın cümleler (kaynak sırasıyla birleşik)
  oracle_plus_lex  : lexical'in 7 öncülü + altın öncül
"""
import json, sys, os, time, random
import numpy as np

sys.path.insert(0, "/home/claude/sm"); sys.path.insert(0, "/home/claude/exp_keep")
from src.guardrail.sentence_matcher import split_sentences, window_spans
from src.guardrail.retrieval import LexicalRetriever, SemanticRetriever, HybridRetriever
from src.guardrail.text_utils import extract_numbers, missing_entities
import semantic_matcher as K1

G = "/home/claude/gold/"
work = json.load(open("/home/claude/sm/reports/h11_model_karsilastirma/work.json", encoding="utf-8"))
L = json.load(open("/home/claude/sm/reports/h11_model_karsilastirma/final_labels.json"))
auto = json.load(open(G + "auto.json")); manual = json.load(open(G + "manual.json"))
gold = {k: [[i] for i in v] for k, v in auto.items()}
gold.update({k: v for k, v in manual.items()})

keys = sorted((k for k, v in L.items() if v[0] in "su"), key=lambda k: tuple(map(int, k.split(":"))))
by_src = {}
for k in keys:
    n, j = k.split(":"); by_src.setdefault(n, []).append(int(j))


def premises(R, n, js):
    sents = split_sentences(work[int(n)]["source"])
    hyps = [work[int(n)]["sents"][j] for j in js]
    texts = []
    for sz in (1, 3):
        for a, b in window_spans(len(sents), sz, 1):
            w = " ".join(sents[a:b])
            if w not in texts: texts.append(w)
    top = R.rank(hyps, texts, 6)
    cc = R.rank(hyps, sents, 3) if len(sents) > 1 else [[] for _ in hyps]
    out = {}
    for q, j in enumerate(js):
        p = [texts[i] for i in top[q]]
        if cc[q]: p.append(" ".join(sents[i] for i in sorted(cc[q])))
        out[f"{n}:{j}"] = p
    return out


def gold_premise(k):
    n = k.split(":")[0]
    sents = split_sentences(work[int(n)]["source"])
    g = gold.get(k) or []
    idx = sorted({grp[0] for grp in g})
    return " ".join(sents[i] for i in idx) if idx else None


if __name__ == "__main__":
    prem_file = G + "premises.json"
    if os.path.exists(prem_file):
        P = json.load(open(prem_file))
    else:
        mini = SemanticRetriever()
        R = {"lexical": LexicalRetriever(),
             "bm25_b075": K1.TurkishBM25Retriever(b=0.75),
             "bm25_b015": K1.TurkishBM25Retriever(b=0.15),
             "minilm_dense": mini,
             "minilm_hybrid_a05": HybridRetriever(mini, alpha=0.5),
             "e5_dense": K1.HybridSemanticRetriever(alpha=1.0),
             "e5_hybrid_a075": K1.HybridSemanticRetriever(alpha=0.75)}
        P = {}
        for name, r in R.items():
            t = time.time(); P[name] = {}
            for n, js in by_src.items(): P[name].update(premises(r, n, js))
            print(name, f"{time.time()-t:.0f}s", flush=True)
        P["oracle_gold"] = {k: ([gold_premise(k)] if gold_premise(k) else P["lexical"][k]) for k in keys}
        P["oracle_plus_lex"] = {k: P["lexical"][k] + ([gold_premise(k)] if gold_premise(k) else []) for k in keys}
        json.dump(P, open(prem_file, "w"), ensure_ascii=False)

    cache_file = G + "nli_cache.json"
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    hyp = {k: work[int(k.split(':')[0])]["sents"][int(k.split(':')[1])] for k in keys}
    todo = sorted({(p, hyp[k]) for name in P for k in keys for p in P[name][k]} - {tuple(x.split("\x1f")) for x in cache})
    print("benzersiz çift:", sum(1 for _ in todo), "önbellekte:", len(cache), flush=True)
    if todo:
        from src.guardrail.berturk_nli import FactCheckNLI
        nli = FactCheckNLI("MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", device="cpu",
                           max_length=512, batch_size=16)
        todo.sort(key=lambda x: len(x[0]))  # benzer uzunluk -> az padding
        t = time.time()
        for s in range(0, len(todo), 256):
            chunk = todo[s:s + 256]
            for (p, h), pr in zip(chunk, nli.predict_proba(chunk)):
                cache[p + "\x1f" + h] = [float(x) for x in pr]
            json.dump(cache, open(cache_file, "w"))
            print(f"{s+len(chunk)}/{len(todo)} {time.time()-t:.0f}s", flush=True)

    guard = {}
    for k in keys:
        src = work[int(k.split(':')[0])]["source"]
        guard[k] = bool(extract_numbers(hyp[k]) - extract_numbers(src)) or bool(missing_entities(hyp[k], src))
    out = {}
    for name in P:
        out[name] = {k: dict(e=max(cache[p + "\x1f" + hyp[k]][0] for p in P[name][k]),
                             g=guard[k], y=L[k][0] == "u", src=k.split(":")[0]) for k in keys}
    json.dump(out, open(G + "cv_rows.json", "w"))
    print("tamam")
