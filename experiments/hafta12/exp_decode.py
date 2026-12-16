"""K3 kopyalama deneyi: kopyalamanın kaynağı LoRA mı, üretim (decoding) ayarları mı?

Aynı 200 test haberinde, baz model (zero-shot) ve LoRA için farklı üretim ayarları denenir.
Her konfigürasyon için:
  - soyutluk: yeni 1/2/3-gram oranı, birebir kopya cümle oranı, ilk cümle ≈ kaynağın 1. cümlesi
  - kalite  : ROUGE-1/2/L (referans: clean_summary; basit kelime tokenizasyonu, kök yok)
  - sadakat : K4 guardrail (lexical, eşik 0.20) kırmızı cümle oranı, ≥1 kırmızı içeren özet oranı
Not: guardrail kırmızı oranı FER değildir (yeni çıktılar etiketsiz); guardrail'in TAHMİNİDİR.

Kullanım (paket kökünden):  python exp_decode.py [--limit N]
"""
import argparse, json, re, time
from collections import Counter

import numpy as np
import torch

from src.summarization.inference import TurkishT5Summarizer, LENGTH_PRESETS
from src.guardrail import GuardrailVerifier, GuardrailConfig
from src.guardrail.sentence_matcher import split_sentences
from src.guardrail.text_utils import tr_lower, clean_summary

ORTA = dict(LENGTH_PRESETS["orta"])
CONFIGS = {
    "A_orta_preset": {},
    "B_lp1.0": {"length_penalty": 1.0},
    "C_encNR3": {"encoder_no_repeat_ngram_size": 3},
    "D_encNR4": {"encoder_no_repeat_ngram_size": 4},
    "D2_encNR6": {"encoder_no_repeat_ngram_size": 6},
    "E_lp1.0_encNR4": {"length_penalty": 1.0, "encoder_no_repeat_ngram_size": 4},
    "F_greedy": {"num_beams": 1},
    "G_minlen10_lp1.0": {"min_length": 10, "length_penalty": 1.0},
    "H_sample_p0.9": {"num_beams": 1, "do_sample": True, "top_p": 0.9, "temperature": 0.9},
}


def tok(s):
    return re.findall(r"\w+", tr_lower(s or ""))


def ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def rouge_n(a, b, n):
    A, B = ngrams(a, n), ngrams(b, n)
    o = sum((A & B).values()); p = o / max(1, sum(A.values())); r = o / max(1, sum(B.values()))
    return 2 * p * r / max(1e-9, p + r)


def rouge_l(a, b):
    d = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = d[j + 1]; d[j + 1] = prev + 1 if x == y else max(d[j + 1], d[j]); prev = cur
    l = d[-1]; p = l / max(1, len(a)); r = l / max(1, len(b))
    return 2 * p * r / max(1e-9, p + r)


def abstractness(summ, src):
    st, srt = tok(summ), tok(src)
    nov = [len(set(ngrams(st, n)) - set(ngrams(srt, n))) / max(1, len(set(ngrams(st, n)))) for n in (1, 2, 3)]
    ns = " ".join(srt)
    sents = split_sentences(summ)
    copy = [len(" ".join(tok(h))) > 15 and " ".join(tok(h)) in ns for h in sents]
    ss = split_sentences(src)
    lead = bool(sents and ss) and len(set(tok(sents[0])) & set(tok(ss[0]))) / max(1, len(set(tok(sents[0])))) >= 0.8
    return dict(words=len(st), nov1=nov[0], nov2=nov[1], nov3=nov[2], copy=np.mean(copy) if copy else 0.0, lead=lead)


def generate(sm, texts, cfg, use_adapter, bs=16, seed=0):
    gen = dict(ORTA); gen.update(cfg); gen["early_stopping"] = True
    if gen.get("num_beams", 1) == 1:
        gen.pop("early_stopping"); gen.pop("length_penalty", None)
    out = []
    torch.manual_seed(seed)
    for s in range(0, len(texts), bs):
        inp = sm.tokenizer([t.strip() for t in texts[s:s + bs]], return_tensors="pt", max_length=sm.max_input_length,
                           padding=True, truncation=True).to(sm.device)
        with torch.no_grad():
            if not use_adapter:
                with sm.model.disable_adapter():
                    ids = sm.model.generate(**inp, **gen)
            else:
                ids = sm.model.generate(**inp, **gen)
        out += [o.strip() for o in sm.tokenizer.batch_decode(ids, skip_special_tokens=True)]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="sonuc_decode"); args = ap.parse_args()
    import os; os.makedirs(args.out, exist_ok=True)
    rows = [json.loads(l) for l in open("data/test_k3_outputs_200.jsonl", encoding="utf-8")]
    if args.limit: rows = rows[:args.limit]
    src = [r["clean_text"] for r in rows]; ref = [r["clean_summary"] for r in rows]

    sm = TurkishT5Summarizer(adapter_path="k3_lora_adapter")
    ver = GuardrailVerifier(GuardrailConfig())

    # Sağlama: A_orta_preset (LoRA) K3'ün kayıtlı lora_orta çıktısını üretiyor mu?
    outputs, table = {}, []
    for model_name, use_ad in (("zero_shot", False), ("lora", True)):
        for cname, cfg in CONFIGS.items():
            t = time.time()
            summ = generate(sm, src, cfg, use_ad)
            gt = time.time() - t
            key = f"{model_name}|{cname}"
            outputs[key] = summ
            ab = [abstractness(s, x) for s, x in zip(summ, src)]
            rg = [(rouge_n(tok(s), tok(r), 1), rouge_n(tok(s), tok(r), 2), rouge_l(tok(s), tok(r))) for s, r in zip(summ, ref)]
            t = time.time()
            reps = [ver.verify(x, s) for x, s in zip(src, summ)]
            vt = time.time() - t
            sent_flags = [r.is_hallucination for rep in reps for r in rep.results]
            row = dict(model=model_name, config=cname,
                       **{k: float(np.mean([a[k] for a in ab])) for k in ab[0]},
                       R1=float(np.mean([g[0] for g in rg])), R2=float(np.mean([g[1] for g in rg])),
                       RL=float(np.mean([g[2] for g in rg])),
                       n_sent=len(sent_flags), red_sent=float(np.mean(sent_flags)) if sent_flags else 0.0,
                       red_summ=float(np.mean([any(r.is_hallucination for r in rep.results) for rep in reps])),
                       empty=sum(not s for s in summ), gen_s=round(gt, 1), ver_s=round(vt, 1))
            if model_name == "lora" and cname == "A_orta_preset" and "lora_orta" in rows[0]:
                row["matches_stored"] = float(np.mean([clean_summary(a) == clean_summary(r["lora_orta"]) for a, r in zip(summ, rows)]))
            if model_name == "zero_shot" and cname == "A_orta_preset" and "zero_shot_orta" in rows[0]:
                row["matches_stored"] = float(np.mean([clean_summary(a) == clean_summary(r["zero_shot_orta"]) for a, r in zip(summ, rows)]))
            table.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            # cümle bazlı döküm (sonradan elle etiketleme için)
            with open(f"{args.out}/{model_name}_{cname}.jsonl", "w", encoding="utf-8") as f:
                for i, (s, rep) in enumerate(zip(summ, reps)):
                    f.write(json.dumps(dict(idx=i, summary=s, sentences=[
                        dict(sentence=r.sentence, red=r.is_hallucination, e=round(r.entailment, 4), reason=r.reason,
                             evidence=r.evidence) for r in rep.results]), ensure_ascii=False) + "\n")
    json.dump(table, open(f"{args.out}/tablo.json", "w"), ensure_ascii=False, indent=1)
    cols = ["words", "nov1", "nov2", "nov3", "copy", "lead", "R1", "R2", "RL", "red_sent", "red_summ"]
    md = ["| model | config | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for r in table:
        md.append(f"| {r['model']} | {r['config']} | " + " | ".join(
            f"{r[c]:.1f}" if c == "words" else f"{r[c]:.3f}" for c in cols) + " |")
    open(f"{args.out}/tablo.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
