"""
Offline smoke test (internet / API anahtari GEREKTIRMEZ). Sentetik Turkce haberlerle butun hatti dener:
  BPE egitimi + encode/decode  ->  ROUGE dogrulugu  ->  MLP gradyan kontrolu  ->
  label_with_ai (mock) + gold split  ->  train_from_scratch  ->  kaydet/yukle  ->  inference

    python -m src.from_scratch.smoke_test
"""
from __future__ import annotations

import csv
import json
import os
import random
import tempfile

import numpy as np

from .data_pipeline import label_with_ai
from .inference_from_scratch import FromScratchSummarizer
from .metrics_rouge import lcs_length, rouge_scores
from .model_mlp import MLP
from .tokenizer_bpe import BPETokenizer, split_sentences, tr_lower
from .train_from_scratch import main as train_main

SUBJECTS = ["Belediye Başkanlığı", "Sağlık Bakanlığı", "Dokuz Eylül Üniversitesi", "Merkez Bankası", "Ulaştırma Bakanlığı",
            "Tarım Müdürlüğü", "Spor Kulübü", "Enerji Şirketi", "Eğitim Fakültesi", "Ticaret Odası"]
TOPICS = ["yeni yatırım programını", "kapsamlı destek paketini", "fiyat düzenlemesini", "bilimsel araştırma merkezini",
          "dijital dönüşüm projesini", "çevre koruma planını", "altyapı çalışmalarını", "burs programını"]
DETAILS = ["Çalışmaların önümüzdeki ay başlayacağı bildirildi.", "Uzmanlar sürecin dikkatle izlenmesi gerektiğini söyledi.",
           "Konuya ilişkin detaylar ilerleyen günlerde paylaşılacak.", "Yetkililer ek bir açıklama yapmadı.",
           "Bölge halkı gelişmeyi olumlu karşıladı.", "Projenin ikinci aşaması gelecek yıl değerlendirilecek.",
           "Toplantıya çok sayıda davetli katıldı.", "Açıklamanın ardından piyasalarda sakin bir seyir izlendi."]


def synth_docs(n: int, seed: int = 0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        subj, topic = rng.choice(SUBJECTS), rng.choice(TOPICS)
        amount, pct = rng.randint(10, 900), rng.randint(2, 60)
        sents = [f"{subj}, {topic} {rng.randint(1, 28)} Mart tarihinde duyurdu.",
                 f"Açıklamaya göre proje için {amount} milyon lira kaynak ayrıldı ve maliyetin yüzde {pct} oranında "
                 f"karşılanacağı belirtildi."]
        sents += rng.sample(DETAILS, rng.randint(3, 6))
        rows.append({"source": "sentetik/test", "url": f"https://ornek.test/haber-{i}", "title": f"{subj} {topic} açıkladı",
                     "text": " ".join(sents), "word_count": len(" ".join(sents).split())})
    return rows


def check(cond: bool, msg: str) -> None:
    print(("  [OK]  " if cond else "  [HATA] ") + msg)
    assert cond, msg


def main() -> None:
    print("1) Turkce yardimcilar")
    check(tr_lower("İSTANBUL IŞIK") == "istanbul ışık", "tr_lower: İ->i, I->ı")
    ss = split_sentences("Dr. Ahmet Yılmaz geldi. Toplantı saat 10.30'da başladı! A. Kaya ise gelmedi. Sonuç: 3. sırada.")
    check(len(ss) == 4 and ss[0].startswith("Dr. Ahmet") and ss[2].startswith("A. Kaya"),
          f"cumle bolucu kisaltmalari koruyor ({len(ss)} cumle: {ss})")

    print("2) BPE")
    rows = synth_docs(120)
    corpus = [r["text"] for r in rows] + [r["title"] for r in rows]
    tok = BPETokenizer().train(corpus, vocab_size=400, min_freq=2)
    sample = "belediye başkanlığı yeni yatırım programını açıkladı"
    ids = tok.encode(sample)
    check(tok.decode(ids) == sample, f"encode/decode gidis-donus (vocab={tok.vocab_size}, merge={len(tok.merges)})")
    check(all(i != tok.unk_id for i in ids), "gorulen metinde <UNK> yok")
    check(len(ids) < len(sample), "alt-kelimeler harf sayisindan kisa (sikistirma var)")
    with tempfile.TemporaryDirectory() as tmp:
        tok.save(os.path.join(tmp, "v.json"))
        tok2 = BPETokenizer.load(os.path.join(tmp, "v.json"))
        check(tok2.encode(sample) == ids, "BPE save/load ayni kodlamayi veriyor")
        check(tok.tokenize("zzzqqq")[-1] == "</w>", "kelime sonu </w>")

        print("3) ROUGE")
        check(abs(rouge_scores("a b c", "a b c")["rouge1"] - 1.0) < 1e-12, "ozdes metin ROUGE-1 = 1")
        check(abs(rouge_scores("a c d", "a b c d")["rougeL"] - 2 * 1.0 * 0.75 / 1.75) < 1e-12, "ROUGE-L (LCS) elle hesapla ayni")
        check(lcs_length(list("ABCBDAB"), list("BDCABA")) == 4, "LCS klasik ornek = 4")
        check(rouge_scores("İSTANBUL'da yağmur", "istanbul'da YAĞMUR")["rouge1"] == 1.0, "Turkce buyuk/kucuk harf duyarsiz")

        print("4) MLP gradyan kontrolu (analitik vs sayisal)")
        rng = np.random.default_rng(1)
        Xg, yg = rng.standard_normal((12, 6)), (rng.random(12) > 0.6).astype(float)
        err = MLP(6, 5, l2=1e-2, seed=3).numerical_gradient_check(Xg, yg, pos_weight=2.5)
        check(err < 1e-5, f"en buyuk bagil gradyan hatasi = {err:.2e}")

        print("5) Veri hatti (mock LLM) + gold split")
        raw, labeled, gold = (os.path.join(tmp, n) for n in ("raw.csv", "labeled.jsonl", "gold.jsonl"))
        with open(raw, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["source", "url", "title", "text", "word_count"])
            w.writeheader(); w.writerows(rows)
        st = label_with_ai.main(["--provider", "mock", "--input", raw, "--output", labeled, "--gold-size", "10",
                                 "--gold-path", gold, "--sleep", "0", "--min-sentences", "3"])
        check(st["labeled"] == len(rows), f"{st['labeled']} haber etiketlendi")
        st2 = label_with_ai.main(["--provider", "mock", "--input", raw, "--output", labeled, "--sleep", "0",
                                  "--min-sentences", "3"])
        check(st2["labeled"] == 0 and st2["skipped_done"] == len(rows), "yeniden calistirma kaldigi yerden devam ediyor")
        rec = json.loads(open(labeled, encoding="utf-8").readline())
        check(set(rec) >= {"source", "url", "title", "text", "sentences", "labels", "summary"}, "kayit alanlari tamam")
        check(sum(1 for _ in open(gold, encoding="utf-8")) == 10, "gold_test 10 kayit")
        check(label_with_ai.validate({"summary": "Bakanlık 999 milyon lira ayırdı bugün", "selected_ids": [0]}, 3,
                                     "Bakanlık 10 milyon lira ayırdı") == "number_not_in_source", "uydurma sayi reddediliyor")
        check(label_with_ai.parse_llm_json('```json\n{"summary": "x y z w", "selected_ids": [0]}\n```') is not None,
              "kod blogu iceren LLM cikti ayristirilabiliyor")
        os.environ["GEMINI_API_KEY"] = ""
        try:
            label_with_ai.call_llm("x", provider="gemini")
            check(False, "bos API anahtari hata vermeli")
        except SystemExit as e:
            check("GEMINI_API_KEY bos" in str(e), "bos API anahtari acik mesajla yakalaniyor (403 yerine)")

        print("6) Egitim + kaydet/yukle + inference")
        art = os.path.join(tmp, "art")
        m = train_main(["--data", labeled, "--gold", gold, "--out-dir", art, "--epochs", "40", "--vocab-size", "400",
                        "--hidden", "12", "--cv", "3"])
        check("cv" in m and m["cv"]["folds"] == 3, "capraz dogrulama calisti")
        hist = m["history"]
        check(hist[-1]["train_loss"] < hist[0]["train_loss"], "egitim kaybi dusuyor")
        check(m["test"]["classification"]["f1"] > 0.5, f"test cumle F1 = {m['test']['classification']['f1']:.3f}")
        check(all(os.path.exists(os.path.join(art, f)) for f in ("vocab.json", "idf.json", "model_mlp.npz", "metrics.json")),
              "artefaktlar yazildi")
        summarizer = FromScratchSummarizer(art)
        res = summarizer.summarize_detailed(rows[0]["text"], rows[0]["title"], top_k=2)
        check(len(res["sentences"]) == len(split_sentences(rows[0]["text"])), "her cumleye skor uretildi")
        check(all(0.0 <= s["score"] <= 1.0 for s in res["sentences"]), "skorlar 0-1 araliginda")
        check(sum(s["selected"] for s in res["sentences"]) == 2 and bool(res["summary"]), "top-2 cumleli ozet uretildi")
        again = FromScratchSummarizer(art).summarize(rows[0]["text"], rows[0]["title"])
        check(again == summarizer.summarize(rows[0]["text"], rows[0]["title"]), "yuklenen model deterministik ayni ozeti veriyor")
        print("\nOrnek ozet:", res["summary"])
    print("\nTUM SMOKE TESTLER GECTI")


if __name__ == "__main__":
    main()
