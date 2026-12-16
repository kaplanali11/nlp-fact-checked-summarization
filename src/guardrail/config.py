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
    model_name: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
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
    # Kaynak cümle bölücü (Hafta 9, K1 & K4): "k1" = src/utils/chunker.split_sentences_tr
    # (unvan/adres/birim kısaltmalarını daha geniş tanır), "k4" = sentence_matcher.split_sentences.
    # Özet cümleleri her zaman K4 bölücüyle bölünür.
    source_splitter: str = "k1"
    # Pencere üst sınırı (NLI tokenizer'ıyla, özel tokenlar dahil). Tek başına aşan cümle alt
    # parçalara bölünür, aşan çok cümleli pencere kısaltılır. None = koruma kapalı.
    # 348 etiketli K3 cümlesinde k1 + 256 ile k4 + koruma yok aynı F1/FER'i verdi
    # (reports/retrieval_k1k4_comparison.md); taşmaya karşı güvenlik için açık.
    max_window_tokens: Optional[int] = 256
    # Pencere seçimi (Hafta 9): "lexical" | "bm25" | "semantic" | "hybrid"
    retriever: str = "lexical"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # --- Karar eşikleri -------------------------------------------------
    # mDeBERTa'ya özgü: CV'nin 5 katında da 0.20 seçildi. Model değiştirirsen yeniden kalibre et
    # (ConvBERT için 0.60). `python -m src.guardrail.eval_calibration` ile ölç.
    entailment_threshold: float = 0.20
    contradiction_threshold: float = 0.50

    # --- Ek kural: sayı koruması ---------------------------------------
    # NLI modelleri "500" -> "900" gibi sayı halüsinasyonlarını sık kaçırır.
    # Özetteki bir sayı kaynakta hiç geçmiyorsa entailment'ı düşürür.
    check_numbers: bool = True

    # --- Ek kural: varlık (özel isim) koruması --------------------------
    # Özetteki özel isim kaynakta hiç geçmiyorsa entailment'ı düşürür
    # (kalibrasyon setinde 30 uydurmanın 7'sini yakaladı; bkz. README).
    check_entities: bool = True
