"""B (soyut stres) setinde retriever karşılaştırması: aynı mDeBERTa, aynı kurallar, uçtan uca F1."""
import pickle, sys, copy, json
sys.path.insert(0, "/home/claude/sm"); sys.path.insert(0, "/home/claude/exp_keep"); sys.path.insert(0, "/home/claude/gold")
from src.guardrail.sentence_matcher import split_sentences, window_spans
from src.guardrail.retrieval import LexicalRetriever, SemanticRetriever, HybridRetriever
import semantic_matcher as K1
from nli import score
from evaluate import prf, best_t, guards

import os
M = os.environ.get("NLI_M", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"); TAU = float(os.environ.get("TAU", "0.2"))
A, B, pop = pickle.load(open("ab.pkl", "rb"))
CFG = dict(num="src", ent="src", cur=1, neg=1)

def win_premises(R, src, hyp):
    sents = split_sentences(src); texts = []
    for sz in (1, 3):
        for a, b in window_spans(len(sents), sz, 1):
            w = " ".join(sents[a:b])
            if w not in texts: texts.append(w)
    p = [texts[i] for i in R.rank([hyp], texts, 6)[0]]
    if len(sents) > 1: p.append(" ".join(sents[i] for i in sorted(R.rank([hyp], sents, 3)[0])))
    return p

def evalB(rows):
    pr = score(M, [(p, r["hyp"]) for r in rows for p in r["prem"]], log=False); k = 0
    for r in rows:
        ps = pr[k:k + len(r["prem"])]; k += len(r["prem"])
        be = max(range(len(ps)), key=lambda j: ps[j][0]); r["e"], r["ev"] = ps[be][0], r["prem"][be]
        r["_g"] = guards(r, CFG)
    out = {}
    for t in (TAU, best_t(rows, CFG)):
        p, rc, f = prf(rows, [(r["e"] < t) or bool(r["_g"]) for r in rows]); out[t] = (p, rc, f)
    D2 = [r for r in rows if r["cfg"] == "lora_D2_encNR6"]; F = [r for r in rows if r["cfg"] == "lora_F_greedy"]
    out["D2"] = prf(D2, [(r["e"] < TAU) or bool(r["_g"]) for r in D2])[2]; out["F"] = prf(F, [(r["e"] < TAU) or bool(r["_g"]) for r in F])[2]
    return out

mini = SemanticRetriever()
RET = {"lexical": LexicalRetriever(), "bm25_b075": K1.TurkishBM25Retriever(b=0.75), "bm25_b015": K1.TurkishBM25Retriever(b=0.15),
       "minilm_hybrid_a05": HybridRetriever(mini, alpha=0.5), "e5_hybrid_a075": K1.HybridSemanticRetriever(alpha=0.75)}
res = {}
for name, R in RET.items():
    rows = copy.deepcopy(B)
    for r in rows: r["prem"] = win_premises(R, r["src"], r["hyp"])
    res[name] = evalB(rows); o = res[name]
    print(f"{name:20s} τ={TAU} P{o[TAU][0]:.2f} R{o[TAU][1]:.2f} F1={o[TAU][2]:.3f} | D2 {o['D2']:.3f} greedy {o['F']:.3f}", flush=True)
# K1 Yol 2: 256 token pasaj, top-3 (concat yok)
from transformers import AutoTokenizer
from chunker import SentenceChunker
tok = AutoTokenizer.from_pretrained(M)
mt = K1.SemanticPassageMatcher(SentenceChunker(tokenizer=tok, max_tokens=256, overlap_sentences=1),
                               K1.HFTransformerEmbedder(model_name="intfloat/multilingual-e5-small"), alpha=0.75)
rows = copy.deepcopy(B)
for r in rows:
    ch = mt.chunker.chunk_text(r["src"], max_chunks=None)
    m = mt.match_claims_to_chunks([(r["hyp"], 0, 0)], ch, top_k=3)[0]
    r["prem"] = [ch[c.chunk_id].text for c in m.candidates]
o = evalB(rows); res["K1_pasaj256_e5"] = o
print(f"{'K1_pasaj256_e5':20s} τ={TAU} P{o[TAU][0]:.2f} R{o[TAU][1]:.2f} F1={o[TAU][2]:.3f} | D2 {o['D2']:.3f} greedy {o['F']:.3f}", flush=True)
json.dump({k: {str(a): b for a, b in v.items()} for k, v in res.items()}, open("retr_B_"+M.split("/")[-1]+".json", "w"), indent=1)
