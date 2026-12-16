# Hafta 9 (K1 & K4): retriever ve K1 entegrasyonu, gerçek pipeline üzerinde karşılaştırma

348 etiketli K3 özet cümlesi (30 uydurma), 428 gösterilen cümle, 255 özet. Model mDeBERTa, eşik 0.20,
birleşik pencere 3, sayı + varlık koruması açık. Google Colab T4 GPU, 16 Aralık 2026.
Betik: `experiments/exp_retrieval.py`.

- Entegrasyon kapalı: K4 cümle bölücü + K4 1 ve 3 cümlelik pencereler
- Entegrasyon açık: K1 cümle bölücü (`split_sentences_tr`) + `build_bounded_windows` (256 token koruması)
- Özet cümleleri iki durumda da K4 bölücüyle bölündü (etiketlerle birebir eşleşsin diye; eşleşmeyen cümle: 0)

| retriever | P | R | F1 | FER cümle | FER özet | kayıp doğru | lexical'a göre karar değişen (iyi/kötü) | s/özet (GPU) |
|---|---|---|---|---|---|---|---|---|
| lexical (K4, mevcut) | 0.800 | 0.800 | **0.800** | 1.5% | 2.4% | 1.5% | – | 0.07 |
| e5_dense (K1, alpha=1.0) | 0.800 | 0.800 | **0.800** | 1.5% | 2.4% | 1.5% | 2 (1/1) | 0.19 |
| k4_hybrid (MiniLM) | 0.774 | 0.800 | 0.787 | 1.5% | 2.4% | 1.8% | 1 (0/1) | 0.16 |
| bm25 b=0.75 | 0.793 | 0.767 | 0.780 | 2.0% | 3.1% | 1.5% | 1 (0/1) | 0.06 |
| k4_semantic (MiniLM) | 0.750 | 0.800 | 0.774 | 1.5% | 2.4% | 2.0% | 2 (0/2) | 0.16 |
| e5_hybrid (K1, alpha=0.75) | 0.767 | 0.767 | 0.767 | 1.8% | 2.7% | 1.8% | 2 (0/2) | 0.18 |
| bm25 b=0.15 (K1 raporunda seçilen) | 0.759 | 0.733 | 0.746 | 2.3% | 3.5% | 1.8% | 3 (0/3) | 0.06 |

Guardrail'siz: FER cümle 7.7%, FER özet 12.2%.

**Entegrasyon açık ve kapalı sonuçları her retriever için birebir aynı.** Entegrasyon pencereleri değiştiriyor
(K1 bölücü 160 kaynağın 21'ini farklı bölüyor, 20 adet 3 cümlelik pencere 256 tokeni aşıyor, 359 özet
cümlesinin 44'ünde seçilen pencereler farklı) ama hiçbir yeşil/kırmızı kararını değiştirmiyor.

## Yorum
- Hiçbir retriever lexical'ı geçmedi. En iyi anlamsal yöntem (e5_dense) lexical'la berabere: 2 kararı değiştirdi,
  biri iyi biri kötü.
- Farklar 1-3 cümle (348'de). İstatistiksel olarak ayırt edilemez; seçim hız ve sadelikle yapılmalı.
- K1 raporundaki dolaylı metrik (TokR@6) BM25 b=0.15'i öne çıkarıyordu; asıl görevde en kötü sonucu o verdi,
  b=0.75 daha iyi. Kanıt terimlerini daha iyi bulmak, ilişki hatası içeren uydurmaları da daha "desteklenmiş"
  gösterebiliyor (ör. "Sadece Şırnak ilinde 500 tutuklu yok", BM25 ile e=0.56).
- İki hybrid uygulamasından K4'ün HybridRetriever'ı (MiniLM, F1 0.787) K1'in HybridSemanticRetriever'ından
  (e5, F1 0.767) biraz iyi.
