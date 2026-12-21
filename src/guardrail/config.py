"""K4 (NLI Güvenlik Denetçisi) yapılandırması.

Tüm eşikler ve model ayarları tek yerde toplanır. Eşikleri körlemesine
varsayılan bırakma: validation setinde (K1'in verdiği) kalibre etmen gerekir.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class GuardrailConfig:
    # --- Model ---------------------------------------------------------
    # DİKKAT: "dbmdz/bert-base-turkish-cased" (eski iskeletteki değer) NLI için
    # İNCE AYARLI DEĞİL; sınıflandırma kafası rastgele başlar ve çıktısı anlamsızdır.
    # NLI (entailment/neutral/contradiction) için ince ayarlı bir model gerekir.
    # Adı HF Hub'da doğrula; erişemiyorsan buradan değiştir.
    # Hafta 11 karşılaştırması (reports/model_comparison.md): 348 etiketli K3 cümlesinde,
    # gruplu 5-katlı CV ile mDeBERTa F1=0.80; ConvBERT 0.62, BERTurk-NLI 0.52, XLM-R-large 0.54.
    # Önceki varsayılan: "emrecan/convbert-base-turkish-mc4-cased-allnli_tr" (eşik 0.60).
    # Hafta 12 (reports/hafta12_stres_kural_nli.md): 8 model, iki sette (A: kopyalayan K3, 348 cümle;
    # B: soyut stres seti, 112 cümle). bge-m3-zeroshot: A F1 0.78 / B F1 0.86 (τ=0.40);
    # mDeBERTa-2mil7: A 0.80 / B 0.74 (τ=0.20). mDeBERTa birebir kopya cümlelerin %21'ine e<0.5
    # veriyordu; bge-m3 kopyaları doğru tanıyor. İkili model: contradiction olasılığı yok (0 döner),
    # bu yüzden CONTRADICTION kararı çıkmaz (kırmızı = NEUTRAL). ~2 kat yavaş (568M parametre).
    # Eski varsayılana dönmek için: model_name="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    # entailment_threshold=0.20
    model_name: str = "MoritzLaurer/bge-m3-zeroshot-v2.0"
    # Modelin config.id2label'ı "LABEL_0" gibi anlamsızsa, indeks sırasına göre
    # etiket isimlerini ver. Örn: ("entailment", "neutral", "contradiction")
    label_order: Optional[Sequence[str]] = None
    device: Optional[str] = None  # None -> cuda varsa cuda, yoksa cpu
    max_length: int = 512
    batch_size: int = 16

    # --- Öncül (kaynak metin) pencereleme ------------------------------
    # Kaynak metin 512 token'a sığmaz. Cümle pencerelerine bölüp her özet
    # cümlesini en alakalı top_k pencereyle eşleştiriyoruz.
    window_sizes: Tuple[int, ...] = (1, 3)  # çok ölçekli pencereler (bkz. sentence_matcher)
    window_stride: int = 1
    top_k_windows: int = 6
    # Birleşik pencere: en alakalı N tek cümle, kaynak sırasıyla tek öncül (0 = kapalı)
    concat_top_k: int = 3
    # Pencere seçimi: "lexical" | "semantic" | "hybrid" (MiniLM) | "e5_hybrid" | "bm25"
    # Hafta 12: varsayılan "e5_hybrid" (K1'in e5 + Türkçe BM25 hibriti, alpha 0.75). Soyut stres setinde
    # doğru kanıtı 1. sıraya koyma 0.911 -> 0.946; guardrail F1'i iki sette de lexical ile aynı
    # (A 0.788 / B 0.838, lexical 0.783 / 0.855; CV A+B 0.828 / 0.821). K3 soyutlaştıkça farkın
    # açılması bekleniyor. Bağımlılıksız (sentence-transformers gerekmez); eski davranış: "lexical".
    retriever: str = "e5_hybrid"
    embedding_model: str = "intfloat/multilingual-e5-small"

    # --- Karar eşikleri -------------------------------------------------
    # bge-m3 için 0.40: τ 0.30-0.50 aralığında iki sette de düz (A 0.75-0.81, B 0.82-0.87).
    # mDeBERTa için 0.20 idi. Model değiştirirsen yeniden kalibre et
    # (`python -m src.guardrail.eval_calibration` ile ölç).
    entailment_threshold: float = 0.40
    contradiction_threshold: float = 0.50

    # --- Ek kural: sayı koruması ---------------------------------------
    # NLI modelleri "500" -> "900" gibi sayı halüsinasyonlarını sık kaçırır.
    # Özetteki bir sayı kaynakta hiç geçmiyorsa entailment'ı düşürür.
    check_numbers: bool = True

    # --- Ek kural: varlık (özel isim) koruması --------------------------
    # Özetteki özel isim kaynakta hiç geçmiyorsa entailment'ı düşürür
    # (kalibrasyon setinde 30 uydurmanın 7'sini yakaladı; bkz. README).
    check_entities: bool = True
    # Eşdeğer adlar (Hafta 12): kaynakta "MHP" varken özetteki "Milliyetçi Hareket Partisi",
    # "Erdoğan" varken "Recep Tayyip Erdoğan" eksik sayılmaz. Liste: aliases.py
    entity_aliases: bool = True

    # --- Ek kural: olumsuzluk koruması (Hafta 12) -----------------------
    # Özetteki olumsuz fiil kaynakta yoksa ama kanıtta aynı fiilin olumlusu varsa (veya tersi)
    # entailment'ı düşürür. Etiketli 460 cümlede (A+B) hiç yanlış alarm vermedi.
    check_negation: bool = True

    # --- İsteğe bağlı: çelişki oylaması (Hafta 12, varsayılan KAPALI) ----
    # >= N öncül güçlü çelişki (c > contradiction_vote_threshold) veriyorsa, bir öncül entailment
    # verse bile cümle kırmızı olur. Soyut (yeniden yazan) özetleyicide F1'i artırır
    # (stres seti 0.74 -> 0.82) ama kopyalayan K3'te yanlış alarmı artırır (0.80 -> 0.72).
    # Özetleyici soyutlaşırsa 2 yap; bkz. reports/hafta12_stres_kural_nli.md
    contradiction_votes: int = 0
    contradiction_vote_threshold: float = 0.90
