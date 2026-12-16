# Hafta 10 — Hata analizi
Model: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` · retriever: `lexical` · sayı koruması: açık · eşikler: E≥0.2, C≥0.5

Halüsinasyon tespiti (n=59): **Precision 1.000 · Recall 0.909 · F1 0.952** (TP=30, FP=0, FN=3, TN=26)

## Kategori bazında

| kategori | gerçek tür | n | sistem |
|---|---|---|---|
| direction_flip | halüsinasyon | 1 | 1/1 kırmızı (hepsi yakalandı) |
| entity_swap | halüsinasyon | 4 | 4/4 kırmızı (hepsi yakalandı) |
| fabricated_event | halüsinasyon | 1 | 1/1 kırmızı (hepsi yakalandı) |
| multi_sentence | sadık | 1 | 0/1 kırmızı |
| negation_polarity | halüsinasyon | 3 | 2/3 kırmızı (1 kaçırıldı) |
| numeric_change | halüsinasyon | 6 | 6/6 kırmızı (hepsi yakalandı) |
| numeric_subtle | halüsinasyon | 1 | 1/1 kırmızı (hepsi yakalandı) |
| numeric_word | halüsinasyon | 1 | 0/1 kırmızı (1 kaçırıldı) |
| overgeneralization | halüsinasyon | 4 | 4/4 kırmızı (hepsi yakalandı) |
| paraphrase | sadık | 25 | 0/25 kırmızı |
| temporal_change | halüsinasyon | 2 | 2/2 kırmızı (hepsi yakalandı) |
| unsupported_addition | halüsinasyon | 10 | 9/10 kırmızı (1 kaçırıldı) |

## Hatalı kararlar

| tür | kategori | gold | tahmin | E/N/C | cümle |
|---|---|---|---|---|---|
| KAÇIRILAN HALÜSİNASYON (yeşil gösterilecekti) | unsupported_addition | neutral | entailment | 0.94/0.04/0.01 | Proje için yurt dışından teknoloji desteği alındı. |
| KAÇIRILAN HALÜSİNASYON (yeşil gösterilecekti) | numeric_word | contradiction | entailment | 0.49/0.20/0.31 | Açılıştan sonra yolcular bir ay boyunca ücretsiz binebilecek. |
| KAÇIRILAN HALÜSİNASYON (yeşil gösterilecekti) | negation_polarity | contradiction | entailment | 0.31/0.36/0.32 | Aşı hastanelerde ücretli olarak yapılacak. |

### Kaçırılanların kanıt penceresi

- *Proje için yurt dışından teknoloji desteği alındı.* ← NLI'nın baktığı kanıt: “Türkiye Uzay Ajansı ve TÜBİTAK UZAY ortaklığıyla yürütülen yeni yerli gözlem uydusu projesinde kritik tasarım aşaması tamamlandı.”
- *Açılıştan sonra yolcular bir ay boyunca ücretsiz binebilecek.* ← NLI'nın baktığı kanıt: “Belediye, şehir merkezindeki trafiği rahatlatmak için yeni bir metro hattının kasım ayında açılacağını duyurdu. Hat, toplam 12 istasyondan oluşuyor ve günde yaklaşık 200 bin yolcu taşıması planlanıyor. Açılış gününde yolcular ilk bir hafta boyunca ücretsiz seyahat edebilecek.”
- *Aşı hastanelerde ücretli olarak yapılacak.* ← NLI'nın baktığı kanıt: “Sağlık Bakanlığı, yeni aşı programının 65 yaş üstü vatandaşlar için ücretsiz olacağını açıkladı. Aşı uygulaması aile sağlığı merkezlerinde yapılacak ve randevu alınması gerekmeyecek. Programın ilk etabı mart ayında başlayacak.”