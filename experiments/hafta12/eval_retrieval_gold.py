"""Guardrail'den BAĞIMSIZ retriever kalitesi: altın kanıt cümlelerine göre.

Altın: her özet cümlesi için onu destekleyen (uydurmada: çarpıttığı) kaynak cümle grupları.
Grup = alternatifler (biri yeterli); tüm gruplar = iddianın tam kanıtı.

Ölçütler (aynı aday kümesi üzerinde, sadece sıralama farklı):
  S@1      : en iyi TEK kaynak cümlesi altın cümlelerden biri mi
  S@3full  : en iyi 3 cümle tüm grupları kapsıyor mu (concat penceresinin içeriği)
  MRR      : ilk altın cümlenin sırası
  W@1full  : en iyi pencere (1|3 cümle) tek başına tam kanıtı içeriyor mu
  P@6full  : guardrail'in NLI'ya verdiği öncüllerden (6 pencere + concat) en az biri tam kanıtı içeriyor mu
             -> guardrail'in "doğru öncülü görme" üst sınırı
"""
import json, sys, re, time
import numpy as np

sys.path.insert(0, "/home/claude/sm")
sys.path.insert(0, "/home/claude/exp_keep")
from src.guardrail.sentence_matcher import split_sentences, window_spans
from src.guardrail.retrieval import LexicalRetriever, SemanticRetriever, HybridRetriever
import semantic_matcher as K1

G = "/home/claude/gold/"
work = json.load(open("/home/claude/sm/reports/h11_model_karsilastirma/work.json", encoding="utf-8"))
labels = json.load(open("/home/claude/sm/reports/h11_model_karsilastirma/final_labels.json"))
S = json.load(open(G + "src_sents.json", encoding="utf-8"))["sents_src"]
auto = json.load(open(G + "auto.json"))
manual = json.load(open(G + "manual.json"))

gold = {}
for k, v in auto.items():
    gold[k] = ([[i] for i in v], "verbatim")
for k, v in manual.items():
    if v:
        gold[k] = (v, "parafraz")
by_src = {}
for k in gold:
    n, j = k.split(":")
    by_src.setdefault(n, []).append(int(j))

# kaynak cümleleri guardrail ile aynı mı?
bad = [n for n in by_src if split_sentences(work[int(n)]["source"]) != S[n]]
assert not bad, bad


def full_scores(R, hyps, items):
    if isinstance(R, HybridRetriever):
        sem, lex = R.semantic.scores(hyps, items), R.lexical.scores(hyps, items)
        a = R.alpha
        return [[a * s + (1 - a) * l for s, l in zip(R._norm(sr), R._norm(lr))] for sr, lr in zip(sem, lex)]
    return R.scores(hyps, items)


def order(row):
    return sorted(range(len(row)), key=lambda j: row[j], reverse=True)


def covers(sentset, groups):
    return all(any(i in sentset for i in g) for g in groups)


def evaluate(name, R):
    rows = []
    t = time.time()
    for n, js in by_src.items():
        sents = S[n]
        hyps = [work[int(n)]["sents"][j] for j in js]
        spans, texts = [], []
        for sz in (1, 3):
            for a, b in window_spans(len(sents), sz, 1):
                w = " ".join(sents[a:b])
                if w not in texts:
                    texts.append(w); spans.append(set(range(a, b)))
        s_sc = full_scores(R, hyps, sents)
        w_sc = full_scores(R, hyps, texts)
        w_top6 = R.rank(hyps, texts, 6)        # guardrail'in gerçek davranışı
        c_top3 = R.rank(hyps, sents, 3) if len(sents) > 1 else [[] for _ in hyps]
        for q, j in enumerate(js):
            k = f"{n}:{j}"
            groups, kind = gold[k]
            gset = {i for g in groups for i in g}
            so = order(s_sc[q])
            first = next(r for r, i in enumerate(so) if i in gset)
            wo = order(w_sc[q])
            prem = [spans[i] for i in w_top6[q]] + ([set(c_top3[q])] if c_top3[q] else [])
            lab = labels[k][0]
            rows.append(dict(key=k, kind=("uydurma" if lab == "u" else kind), n_sent=len(sents),
                             S1=so[0] in gset, S3full=covers(set(so[:3]), groups), RR=1 / (first + 1),
                             W1full=covers(spans[wo[0]], groups),
                             P6full=any(covers(p, groups) for p in prem),
                             trivial=len(texts) <= 6))
    print(f"{name}: {time.time()-t:.0f}s", flush=True)
    return rows


def eval_passages(name, matcher):
    """K1 Yol 2: 256 token pasaj, top_k=3. Kapsama: cümle metni pasaj metninde geçiyor mu."""
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    rows, plen = [], []
    for n, js in by_src.items():
        sents = S[n]
        src = work[int(n)]["source"]
        chunks = matcher.chunker.chunk_text(src, max_chunks=None)
        ctext = [norm(c.text) for c in chunks]
        plen += [sum(1 for s in sents if norm(s) in c) for c in ctext]
        cover = [{i for i, s in enumerate(sents) if norm(s) in c} for c in ctext]
        claims = [(work[int(n)]["sents"][j], 0, 0) for j in js]
        res = matcher.match_claims_to_chunks(claims, chunks, top_k=3)
        for q, j in enumerate(js):
            k = f"{n}:{j}"
            groups, kind = gold[k]
            cands = res[q].candidates
            ids = [c.chunk_id for c in cands]
            lab = labels[k][0]
            rows.append(dict(key=k, kind=("uydurma" if lab == "u" else kind), n_sent=len(sents),
                             P1full=covers(cover[ids[0]], groups),
                             P3full=any(covers(cover[i], groups) for i in ids),
                             trivial=len(chunks) <= 3))
    print(f"{name}: ort. pasaj = {np.mean(plen):.1f} cümle", flush=True)
    return rows


if __name__ == "__main__":
    out = {}
    out["lexical"] = evaluate("lexical", LexicalRetriever())
    out["bm25_b075"] = evaluate("bm25_b075", K1.TurkishBM25Retriever(b=0.75))
    out["bm25_b015"] = evaluate("bm25_b015", K1.TurkishBM25Retriever(b=0.15))
    mini = SemanticRetriever()
    out["minilm_dense"] = evaluate("minilm_dense", mini)
    out["minilm_hybrid_a05"] = evaluate("minilm_hybrid_a05", HybridRetriever(mini, alpha=0.5))
    out["e5_dense"] = evaluate("e5_dense", K1.HybridSemanticRetriever(alpha=1.0))
    out["e5_hybrid_a075"] = evaluate("e5_hybrid_a075", K1.HybridSemanticRetriever(alpha=0.75))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
    emb = K1.HFTransformerEmbedder(model_name="intfloat/multilingual-e5-small")
    from chunker import SentenceChunker
    ch = SentenceChunker(tokenizer=tok, max_tokens=256, overlap_sentences=1)
    out["K1_passage_e5_a075"] = eval_passages("K1_passage", K1.SemanticPassageMatcher(ch, emb, alpha=0.75))
    json.dump(out, open(G + "retrieval_gold_rows.json", "w"))
