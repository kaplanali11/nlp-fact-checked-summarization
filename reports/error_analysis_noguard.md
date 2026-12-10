# Hafta 10 — Hata analizi
Model: `emrecan/convbert-base-turkish-mc4-cased-allnli_tr` · retriever: `lexical` · sayı koruması: KAPALI · eşikler: E≥0.6, C≥0.5

Halüsinasyon tespiti (n=59): **Precision 1.000 · Recall 1.000 · F1 1.000** (TP=33, FP=0, FN=0, TN=26)

## Kategori bazında

| kategori | gerçek tür | n | sistem |
|---|---|---|---|
| direction_flip | halüsinasyon | 1 | 1/1 kırmızı (yakalandı) |
| entity_swap | halüsinasyon | 4 | 4/4 kırmızı (yakalandı) |
| fabricated_event | halüsinasyon | 1 | 1/1 kırmızı (yakalandı) |
| multi_sentence | sadık | 1 | 0/1 kırmızı (yanlış alarm) |
| negation_polarity | halüsinasyon | 3 | 3/3 kırmızı (yakalandı) |
| numeric_change | halüsinasyon | 6 | 6/6 kırmızı (yakalandı) |
| numeric_subtle | halüsinasyon | 1 | 1/1 kırmızı (yakalandı) |
| numeric_word | halüsinasyon | 1 | 1/1 kırmızı (yakalandı) |
| overgeneralization | halüsinasyon | 4 | 4/4 kırmızı (yakalandı) |
| paraphrase | sadık | 25 | 0/25 kırmızı (yanlış alarm) |
| temporal_change | halüsinasyon | 2 | 2/2 kırmızı (yakalandı) |
| unsupported_addition | halüsinasyon | 10 | 10/10 kırmızı (yakalandı) |

## Hatalı kararlar

Hata yok.

### Kaçırılanların kanıt penceresi
