"""B (soyut stres) setinde aramanın kalitesi, altın kanıta göre (guardrail'den bağımsız)."""
import json, pickle, re, sys
import numpy as np
sys.path.insert(0, "/home/claude/sm"); sys.path.insert(0, "/home/claude/exp_keep")
from src.guardrail.sentence_matcher import split_sentences, window_spans
from src.guardrail.retrieval import LexicalRetriever, SemanticRetriever, HybridRetriever
import semantic_matcher as K1
A, B, pop = pickle.load(open("/home/claude/rules/ab.pkl", "rb"))
gold = json.load(open("gold.json"))

def full_scores(R, hyps, items):
    if isinstance(R, HybridRetriever):
        sem, lex = R.semantic.scores(hyps, items), R.lexical.scores(hyps, items)
        return [[R.alpha * s + (1 - R.alpha) * l for s, l in zip(R._norm(sr), R._norm(lr))] for sr, lr in zip(sem, lex)]
    return R.scores(hyps, items)
order = lambda row: sorted(range(len(row)), key=lambda j: row[j], reverse=True)
covers = lambda s, g: all(any(i in s for i in grp) for grp in g)

def ev(R):
    out = []
    for r in B:
        g = gold[r["key"]]; gset = {i for grp in g for i in grp}
        sents = split_sentences(r["src"]); spans, texts = [], []
        for sz in (1, 3):
            for a, b in window_spans(len(sents), sz, 1):
                w = " ".join(sents[a:b])
                if w not in texts: texts.append(w); spans.append(set(range(a, b)))
        so = order(full_scores(R, [r["hyp"]], sents)[0]); wo = order(full_scores(R, [r["hyp"]], texts)[0])
        top6 = R.rank([r["hyp"]], texts, 6)[0]; c3 = R.rank([r["hyp"]], sents, 3)[0] if len(sents) > 1 else []
        prem = [spans[i] for i in top6] + ([set(c3)] if c3 else [])
        out.append(dict(y=r["y"], w=r["w"], cfg=r["cfg"], n=len(sents), S1=so[0] in gset, S3=covers(set(so[:3]), g),
                        RR=1 / (1 + next(k for k, i in enumerate(so) if i in gset)), W1=covers(spans[wo[0]], g),
                        P6=any(covers(p, g) for p in prem)))
    return out

def passages(matcher):
    norm = lambda s: re.sub(r"\s+", " ", s).strip(); out = []
    for r in B:
        g = gold[r["key"]]; sents = split_sentences(r["src"])
        ch = matcher.chunker.chunk_text(r["src"], max_chunks=None)
        cov = [{i for i, s in enumerate(sents) if norm(s) in norm(c.text)} for c in ch]
        ids = [c.chunk_id for c in matcher.match_claims_to_chunks([(r["hyp"], 0, 0)], ch, top_k=3)[0].candidates]
        out.append(dict(y=r["y"], w=r["w"], cfg=r["cfg"], n=len(sents), P1=covers(cov[ids[0]], g), P3=any(covers(cov[i], g) for i in ids),
                        triv=len(ch) <= 3))
    return out

mini = SemanticRetriever()
RET = {"lexical (bizim, varsayılan)": LexicalRetriever(), "BM25 b=0.15 (K1)": K1.TurkishBM25Retriever(b=0.15),
       "BM25 b=0.75 (K1)": K1.TurkishBM25Retriever(b=0.75), "MiniLM dense (bizim)": mini,
       "MiniLM hibrit (bizim)": HybridRetriever(mini, alpha=0.5), "e5 dense (K1)": K1.HybridSemanticRetriever(alpha=1.0),
       "e5 hibrit 0.75 (K1)": K1.HybridSemanticRetriever(alpha=0.75)}
res = {}
wm = lambda rows, f: sum(r["w"] * r[f] for r in rows) / sum(r["w"] for r in rows)
for name, R in RET.items():
    rows = ev(R); res[name] = rows
    u = [r for r in rows if r["y"]]; lng = [r for r in rows if r["n"] >= 10]
    print(f"{name:28s} S@1={np.mean([r['S1'] for r in rows]):.3f} S@3tam={np.mean([r['S3'] for r in rows]):.3f} "
          f"MRR={np.mean([r['RR'] for r in rows]):.3f} W1tam={np.mean([r['W1'] for r in rows]):.3f} P6tam={np.mean([r['P6'] for r in rows]):.3f} | "
          f"uydurma S@1={np.mean([r['S1'] for r in u]):.3f} | uzun(n={len(lng)}) S@1={np.mean([r['S1'] for r in lng]):.3f} W1={np.mean([r['W1'] for r in lng]):.3f}", flush=True)
from transformers import AutoTokenizer
from chunker import SentenceChunker
tok = AutoTokenizer.from_pretrained("MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
m = K1.SemanticPassageMatcher(SentenceChunker(tokenizer=tok, max_tokens=256, overlap_sentences=1),
                              K1.HFTransformerEmbedder(model_name="intfloat/multilingual-e5-small"), alpha=0.75)
rows = passages(m); res["K1 pasaj 256"] = rows
print(f"{'K1 pasaj 256 (ilk/ilk 3)':28s} P1tam={np.mean([r['P1'] for r in rows]):.3f} P3tam={np.mean([r['P3'] for r in rows]):.3f} | aramasız (≤3 pasaj) oranı={np.mean([r['triv'] for r in rows]):.2f}")
json.dump(res, open("eval_B_rows.json", "w"))
