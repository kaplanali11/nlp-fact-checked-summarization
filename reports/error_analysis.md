# Hafta 10 — Hata analizi
Model: `emrecan/convbert-base-turkish-mc4-cased-allnli_tr` · retriever: `lexical` · sayı koruması: açık · eşikler: E≥0.6, C≥0.5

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


## K3 gerçek özetleri (etiketsiz — elle doğrulanmalı)

**deu_ai_merkezi** — doğrulanan oran: 100%

- 🟢 `entailment` (0.99) Dokuz Eylül Üniversitesi, Tınaztepe Yerleşkesi bünyesinde ileri teknoloji ve yapay zeka araştırma merkezinin temellerinin atıldığını duyurdu.

**merkez_bankasi** — doğrulanan oran: 100%

- 🟢 `entailment` (0.98) Merkez Bankası Para Politikası Kurulu, politika faizini 250 baz puan artırarak yüzde 45 seviyesine çıkardığını açıkladı.

**uzay_uydusu** — doğrulanan oran: 100%

- 🟢 `entailment` (0.94) Türkiye Uzay Ajansı ve TÜBİTAK UZAY ortaklığıyla yürütülen yeni yerli gözlem uydusu projesinde kritik tasarım aşaması tamamlandı.

**metro_hatti** — doğrulanan oran: 0%

- 🔴 `neutral` (0.75) İstanbul Büyükşehir Belediyesi, şehir merkezindeki trafiği rahatlatmak için yeni metro hattının kasım ayında açılacağını duyurdu.

**asi_programi** — doğrulanan oran: 100%

- 🟢 `entailment` (0.98) Sağlık Bakanlığı, yeni aşı programının 65 yaş üstü vatandaşlar için ücretsiz olacağını açıkladı.

**arkeoloji_kazisi** — doğrulanan oran: 100%

- 🟢 `entailment` (0.98) Ege Denizi'nde yeni bir su altı arkeoloji kazısı başlattı.
- 🟢 `entailment` (0.97) Enkazdaki amforaların bir kısmı İzmir Arkeoloji Müzesi'ne gönderildi

**mufredat** — doğrulanan oran: 100%

- 🟢 `entailment` (0.98) Milli Eğitim Bakanlığı, yeni müfredatın 2027-2028 eğitim öğretim yılında uygulanmaya başlayacağını açıkladı.
