# K4 Hafta 11: NLI model karşılaştırması (K3 çıktıları, 348 etiketli benzersiz cümle, 30 uydurma)

Skorlar Google Colab T4 GPU üzerinde üretildi (`k4_nli_karsilastirma.ipynb`, Drive `k4_colab/`).
Her cümle için öncüller: top-6 pencere (1 ve 3 cümlelik) + birleşik pencere (en alakalı 3 tek cümle).
Bayrak = entailment < eşik VEYA sayı uyuşmazlığı VEYA varlık (özel isim) uyuşmazlığı.

## Gruplu 5-katlı çapraz doğrulama (kaynak metne göre gruplu; eşik eğitim katında seçilir)

| Model | Birleşik pencere | Seçilen eşikler | P | R | F1 | FER cümle | FER özet | Kaybedilen doğru |
|---|---|---|---|---|---|---|---|---|
| MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 | evet | 0.2 ×5 | 0.800 | 0.800 | **0.800** | 1.5% | 2.4% | 1.5% |
| MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 | hayır | 0.2, 0.2, 0.2, 0.05, 0.05 | 0.724 | 0.700 | 0.712 | 2.5% | 3.9% | 2.0% |
| emrecan/convbert-base-turkish-mc4-cased-allnli_tr | evet | 0.6 ×5 | 0.727 | 0.533 | 0.615 | 4.2% | 6.3% | 1.5% |
| emrecan/convbert-base-turkish-mc4-cased-allnli_tr | hayır | 0.75, 0.75, 0.75, 0.55, 0.75 | 0.515 | 0.567 | 0.540 | 4.1% | 5.9% | 4.6% |
| joeddav/xlm-roberta-large-xnli | evet | 0.75, 0.75, 0.2, 0.3, 0.75 | 0.636 | 0.467 | 0.538 | 4.7% | 7.1% | 2.0% |
| joeddav/xlm-roberta-large-xnli | hayır | 0.75, 0.75, 0.25, 0.35, 0.75 | 0.517 | 0.500 | 0.508 | 4.5% | 6.7% | 3.8% |
| emrecan/bert-base-turkish-cased-allnli_tr (BERTurk) | evet | 0.85, 0.85, 0.1, 0.9, 0.8 | 0.536 | 0.500 | 0.517 | 4.3% | 6.3% | 3.3% |
| emrecan/bert-base-turkish-cased-allnli_tr (BERTurk) | hayır | 0.8, 0.8, 0.1, 0.85, 0.8 | 0.444 | 0.533 | 0.485 | 4.1% | 5.9% | 5.3% |

Guardrail'siz: FER cümle 7.7%, FER özet 12.2% (428 gösterilen cümle, 255 özet).

## Bileşen ablasyonu (sabit eşik 0.60, tüm veri)

| Model | yalnız NLI | + sayı | + sayı + varlık | + sayı + varlık + birleşik |
|---|---|---|---|---|
| ConvBERT | 0.508 | 0.533 | 0.548 | 0.615 |
| BERTurk | 0.481 | 0.536 | 0.508 | 0.538 |
| mDeBERTa | 0.376 | 0.417 | 0.419 | 0.431 |
| XLM-R-large | 0.360 | 0.453 | 0.533 | 0.566 |

(F1 değerleri. mDeBERTa 0.60'ta çok fazla yanlış alarm veriyor; eşiği 0.20 olmalı.)

## GPU süresi (2463 öncül-hipotez çifti, T4)

ConvBERT 32.7 s · BERTurk 30.3 s · mDeBERTa 21.6 s · XLM-R-large 117.8 s.

## Notlar

- ConvBERT CPU (yerel) ve GPU (Colab) skorları aynı birleşik F1'i verdi (0.615): sonuçlar tekrarlanabilir.
- XLM-R-large'ın tokenizer'ı transformers 5 ile yüklenemedi; aynı sözlüğe sahip `FacebookAI/xlm-roberta-large`
  tokenizer'ı kullanıldı.
- Çapraz doğrulama yalnız eşik seçimini kapsar. Varlık koruması ve birleşik pencere bu veriye bakılarak tasarlandı.
