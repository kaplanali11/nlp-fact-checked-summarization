# K4 Hafta 11: Guardrail değerlendirmesi ve Factuality Error Rate (K3 çıktıları)

Model `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, entailment eşiği 0.2, birleşik pencere 3, sayı koruması True, varlık koruması True, retriever lexical, kaynak bölücü k1, pencere üst sınırı 256. Özet başına ortalama süre: 1.07 s.
Eşleşmeyen cümle: 0 (0 olmalı: pipeline'ın böldüğü cümleler etiketli cümlelerle birebir aynı).

## Halüsinasyon tespiti (benzersiz cümle n=348, uydurma=30)

| Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|
| 0.800 | 0.800 | 0.800 | 24 | 6 | 6 |

## Factuality Error Rate (428 gösterilen cümle, 255 özet; %95 GA: özet düzeyinde bootstrap)

| | Guardrail'siz | Guardrail'li |
|---|---|---|
| FER (cümle) | 7.7% [5.1%, 10.4%] | 1.5% [0.5%, 2.8%] |
| FER (özet: ≥1 uydurma) | 12.2% [9.1%, 15.2%] | 2.4% [1.1%, 3.7%] |
| Yeşil (güvenilir) gösterilen cümle | 100% | 92.3% |
| Yanlışlıkla kırmızı yapılan doğru cümle | 0% | 1.5% |

## Şablon bazında

| K3 varyantı | cümle | özet | FER yok | FER guardrail | FER özet yok | FER özet guardrail |
|---|---|---|---|---|---|---|
| lora_orta | 142 | 98 | 6.3% | 0.0% | 9.2% | 0.0% |
| lora_uzun | 176 | 97 | 6.2% | 1.8% | 10.3% | 3.1% |
| zero_shot_uzun | 110 | 60 | 11.8% | 3.1% | 20.0% | 5.0% |

## Kaçırılan uydurmalar (FN)

- e=0.95 c=0.04: Seçim sonucunda merkez sağ Cumhuriyetçi Parti (LR) liderliğindeki ittifak ancak 45 milletvekili çıkarabilmişti.
- e=0.98 c=0.00: İşverenlerin aileleri ile daha çok vakit geçirmesi ve birlikte seyahat edebilme imkanı bulması hedefleniyor.
- e=1.00 c=0.00: İki ülkenin havacı üniforması içinde askeri birliği denetlediği görülüyor.
- e=0.98 c=0.01: BİST 100, 2018 yılının başından bu yana yüzde 17 yükselmesi 'nın artırması sonrası piyasalar durulmadı.
- e=0.69 c=0.29: Geçtiğimiz yıl Facebook'tan yaptığı paylaşımla artık Facebook'un güvenlik biriminin başında olduğunu duyurdu.
- e=0.29 c=0.04: Fenerbahçe Spor Kulübü Başkanı Zeki Sarı, `` Ben de bir Fenerbahçeli olarak bu adını taşımaktan mutluyum '' dedi.

## Yanlış alarmlar (FP)

- e=0.67 entity_mismatch: aniga: Beşiktaş’taki İstanbul 14’üncü Ağır Ceza Mahkemesi Başkanı Erkan Canak’ın tahliye karşılığı 1 milyon dolar aldığı öne sürülen eski Özel Yetk
- e=0.98 entity_mismatch: dostuluk: Muratpaşa Belediyesi, tarihi Üç Kapılar mevkisinde Rusya Dostluk ve Kültür Derneği işbirliğiyle "Rusya Dostuluk Günü" etkinliği düzenlendi.
- e=0.08 : Yılmaz Erdoğan, eski eşi Belçim Bilgin ve kızı Berfin Erdoğan ile bir süre sonra Bebek'te bir araya geldi.
- e=0.69 entity_mismatch: aniga: Beşiktaş’taki İstanbul 14’üncü Ağır Ceza Mahkemesi Başkanı Erkan Canak’ın tahliye karşılığı 1 milyon dolar aldığı öne sürülen eski Özel Yetk
- e=0.00 : İstanbul Tuzla'da özel bir hastane önündeki aracın içinde silah sesi gelmesine üzerine vatandaşlar polise bilgi verdi.
- e=0.00 : Dün alış ağırlıklı bir seyir izleyerek 160 lirayı test eden altının gram fiyatı, bir önceki kapanış seviyesine göre yüzde 0,31 yükselerek gü
