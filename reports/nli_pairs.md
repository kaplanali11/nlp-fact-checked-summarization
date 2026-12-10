# Hafta 8 — NLI çift testi
Model: `emrecan/convbert-base-turkish-mc4-cased-allnli_tr`

## Elle etiketli [kanıt, özet] çiftleri (n=59)
**Doğruluk: 0.932** · ECE: 0.066 · ort. güven (doğru/yanlış): 0.955 / 0.944

| sınıf | P | R | F1 | destek |
|---|---|---|---|---|
| entailment | 1.000 | 1.000 | 1.000 | 26 |
| neutral | 0.750 | 0.900 | 0.818 | 10 |
| contradiction | 0.952 | 0.870 | 0.909 | 23 |

Karışıklık matrisi (satır=gerçek, sütun=tahmin):

| gerçek \ tahmin | entailment | neutral | contradiction |
|---|---|---|---|
| entailment | 26 | 0 | 0 |
| neutral | 0 | 9 | 1 |
| contradiction | 0 | 3 | 20 |

Güven kalibrasyonu:

| aralık | n | ort. güven | doğruluk |
|---|---|---|---|
| 0.4-0.6 | 2 | 0.523 | 1.000 |
| 0.6-0.8 | 1 | 0.651 | 1.000 |
| 0.8-1.0 | 56 | 0.975 | 0.929 |

Entailment eşiği taraması (pozitif = halüsinasyon):

| eşik | P | R | F1 | FP | FN |
|---|---|---|---|---|---|
| 0.300 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 0.500 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 0.600 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 0.700 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 0.800 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 0.900 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| 0.950 | 0.943 | 1.000 | 0.971 | 2 | 0 |

### Yanlış sınıflananlar

| kategori | gerçek | tahmin | özet cümlesi |
|---|---|---|---|
| unsupported_addition | neutral | contradiction | Rektör açılışa Cumhurbaşkanı'nı davet etti. |
| numeric_word | contradiction | neutral | Açılıştan sonra yolcular bir ay boyunca ücretsiz binebilecek. |
| overgeneralization | contradiction | neutral | Program tüm yaş gruplarını kapsıyor. |
| overgeneralization | contradiction | neutral | Öğretmen eğitimleri sadece çevrim içi yapılacak. |

## XNLI-tr test (genel sağlık kontrolü) (n=600)
**Doğruluk: 0.817** · ECE: 0.079 · ort. güven (doğru/yanlış): 0.918 / 0.798

| sınıf | P | R | F1 | destek |
|---|---|---|---|---|
| entailment | 0.893 | 0.717 | 0.796 | 198 |
| neutral | 0.744 | 0.863 | 0.799 | 205 |
| contradiction | 0.842 | 0.868 | 0.855 | 197 |

Karışıklık matrisi (satır=gerçek, sütun=tahmin):

| gerçek \ tahmin | entailment | neutral | contradiction |
|---|---|---|---|
| entailment | 142 | 40 | 16 |
| neutral | 12 | 177 | 16 |
| contradiction | 5 | 21 | 171 |

Güven kalibrasyonu:

| aralık | n | ort. güven | doğruluk |
|---|---|---|---|
| 0.4-0.6 | 36 | 0.525 | 0.528 |
| 0.6-0.8 | 88 | 0.711 | 0.648 |
| 0.8-1.0 | 476 | 0.958 | 0.870 |

Entailment eşiği taraması (pozitif = halüsinasyon):

| eşik | P | R | F1 | FP | FN |
|---|---|---|---|---|---|
| 0.300 | 0.887 | 0.938 | 0.912 | 48 | 25 |
| 0.500 | 0.871 | 0.960 | 0.914 | 57 | 16 |
| 0.600 | 0.862 | 0.965 | 0.911 | 62 | 14 |
| 0.700 | 0.839 | 0.975 | 0.902 | 75 | 10 |
| 0.800 | 0.817 | 0.978 | 0.890 | 88 | 9 |
| 0.900 | 0.783 | 0.985 | 0.872 | 110 | 6 |
| 0.950 | 0.747 | 0.990 | 0.851 | 135 | 4 |
