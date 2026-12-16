"""İki değerlendirme seti: A = 348 etiketli K3 cümlesi (kopya ağırlıklı), B = 120 cümlelik soyut stres seti."""
import json, sys
sys.path.insert(0, "/home/claude/sm")
from src.guardrail.sentence_matcher import split_sentences, window_spans
from src.guardrail.retrieval import LexicalRetriever

def lexical_premises(source, hyp, R=LexicalRetriever()):
    sents = split_sentences(source); texts = []
    for sz in (1, 3):
        for a, b in window_spans(len(sents), sz, 1):
            w = " ".join(sents[a:b])
            if w not in texts: texts.append(w)
    p = [texts[i] for i in R.rank([hyp], texts, 6)[0]]
    if len(sents) > 1:
        p.append(" ".join(sents[i] for i in sorted(R.rank([hyp], sents, 3)[0])))
    return p

def load():
    work = json.load(open("/home/claude/sm/reports/h11_model_karsilastirma/work.json", encoding="utf-8"))
    L = json.load(open("/home/claude/sm/reports/h11_model_karsilastirma/final_labels.json"))
    PA = json.load(open("/home/claude/gold/premises.json"))["lexical"]
    A = []
    for k, v in L.items():
        if v[0] not in "su": continue
        n, j = map(int, k.split(":"))
        A.append(dict(key=k, set="A", src=work[n]["source"], hyp=work[n]["sents"][j], y=v[0] == "u",
                      group=str(n), w=1.0, prem=PA[k]))
    srcs = [json.loads(l)["clean_text"] for l in open("/home/claude/dec/pkg/data/test_k3_outputs_200.jsonl")]
    it = json.load(open("/home/claude/stress/items.json")); LB = json.load(open("/home/claude/stress/labels.json"))
    # katman ağırlıkları: örnekleme guardrail kararına göre tabakalı yapıldı
    pop = {}
    for cfg in ("lora_D2_encNR6", "lora_F_greedy"):
        R = [json.loads(l) for l in open(f"/home/claude/dec/sonuc/{cfg}.jsonl")]
        for red in (True, False):
            pop[(cfg, red)] = sum(1 for r in R for s in r["sentences"] if s["red"] == red and len(s["sentence"]) >= 25)
    B = []
    for i, x in enumerate(it):
        lab = LB[str(i)]
        if lab == "b": continue
        n_samp = sum(1 for z in it if z["cfg"] == x["cfg"] and z["red0"] == x["red0"])
        B.append(dict(key=x["id"], set="B", cfg=x["cfg"], src=srcs[x["idx"]], hyp=x["sentence"], y=lab == "u",
                      group=f"{x['cfg']}:{x['idx']}", w=pop[(x["cfg"], x["red0"])] / n_samp, red0=x["red0"]))
    for b in B: b["prem"] = lexical_premises(b["src"], b["hyp"])
    return A, B, pop
