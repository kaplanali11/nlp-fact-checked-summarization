# K4 Hafta 11: Guardrail değerlendirmesi ve Factuality Error Rate (K3 çıktıları)

Model `MoritzLaurer/bge-m3-zeroshot-v2.0`, entailment eşiği 0.4, birleşik pencere 3, sayı koruması True, varlık koruması True, retriever lexical. Özet başına ortalama süre: 1.00 s.
Eşleşmeyen cümle: 0 (0 olmalı: pipeline'ın böldüğü cümleler etiketli cümlelerle birebir aynı).

## Halüsinasyon tespiti (benzersiz cümle n=348, uydurma=30)

| Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|
| 0.692 | 0.900 | 0.783 | 27 | 12 | 3 |

## Factuality Error Rate (428 gösterilen cümle, 255 özet; %95 GA: özet düzeyinde bootstrap)

| | Guardrail'siz | Guardrail'li |
|---|---|---|
| FER (cümle) | 7.7% [5.1%, 10.4%] | 0.8% [0.0%, 1.8%] |
| FER (özet: ≥1 uydurma) | 12.2% [9.1%, 15.2%] | 1.2% [0.0%, 1.9%] |
| Yeşil (güvenilir) gösterilen cümle | 100% | 90.2% |
| Yanlışlıkla kırmızı yapılan doğru cümle | 0% | 3.0% |

## Şablon bazında

| K3 varyantı | cümle | özet | FER yok | FER guardrail | FER özet yok | FER özet guardrail |
|---|---|---|---|---|---|---|
| lora_orta | 142 | 98 | 6.3% | 0.0% | 9.2% | 0.0% |
| lora_uzun | 176 | 97 | 6.2% | 1.2% | 10.3% | 2.1% |
| zero_shot_uzun | 110 | 60 | 11.8% | 1.0% | 20.0% | 1.7% |

## Kaçırılan uydurmalar (FN)

- e=0.95 c=0.00: Seçim sonucunda merkez sağ Cumhuriyetçi Parti (LR) liderliğindeki ittifak ancak 45 milletvekili çıkarabilmişti.
- e=0.70 c=0.00: İki ülkenin havacı üniforması içinde askeri birliği denetlediği görülüyor.
- e=0.83 c=0.00: BİST 100, 2018 yılının başından bu yana yüzde 17 yükselmesi 'nın artırması sonrası piyasalar durulmadı.

## Yanlış alarmlar (FP)

- e=0.07 : Beşiktaş’taki İstanbul 14’üncü Ağır Ceza Mahkemesi Başkanı Erkan Canak’ın tahliye karşılığı 1 milyon dolar aldığı öne sürülen eski Özel Yetk
- e=0.96 entity_mismatch: dostuluk: Muratpaşa Belediyesi, tarihi Üç Kapılar mevkisinde Rusya Dostluk ve Kültür Derneği işbirliğiyle "Rusya Dostuluk Günü" etkinliği düzenlendi.
- e=0.15 : Brezilyalı futbolcu Neymar, Peru maçının hemen sonrasında elendiğimiz için büyük hayal kırıklığı yaşamıştı ve kızgınlığımı o sözlerle dile g
- e=0.09 : Yılmaz Erdoğan, eski eşi Belçim Bilgin ve kızı Berfin Erdoğan ile bir süre sonra Bebek'te bir araya geldi.
- e=0.39 : Venezuela Devlet Başkanı Maduro, "Barışçıl bir hükümeti, askeri müdahale ile tehdit etmek ne ile açıklanabilir?"
- e=0.19 : Cumhurbaşkanı Recep Tayyip Erdoğan, Türkiye savunma sanayisinde 15 yıl önce muhtaçken şimdi ihtiyaçlarının büyük kısmını kendi karşılar hale
- e=0.05 : Beşiktaş’taki İstanbul 14’üncü Ağır Ceza Mahkemesi Başkanı Erkan Canak’ın tahliye karşılığı 1 milyon dolar aldığı öne sürülen eski Özel Yetk
- e=0.35 : İstanbul'da örgüte mensup olduğu, ankesörlü ve sabit telefon hatları üzerinden "mahrem imamlarla" iletişime geçtiği iddia edilen 170 kişiye 
- e=0.08 : Brezilyalı futbolcu Neymar, Peru maçının hemen sonrasında elendiğimiz için büyük hayal kırıklığı yaşamıştım ve kızgınlığımı o sözlerle dile 
- e=0.12 : Atatürk Kongre Kültür Merkezi’nde Bursalı sanatsever Kenan Doğulu, ile bu yılın ilk konserini Bursa Nilüfer Belediyesi'nin düzenlediği etkin
- e=0.02 : Avustralya Başbakanı Julia Gillard, Canberra'da avustralya Stratejik Politika Enstitüsü'nde yaptığı konuşmada Afgan askerlerinin 10 yıl süre
- e=0.09 : CHP Grup Başkanvekili Akif Hamzaçebi, TBMM'deki basın toplantısında Cumhurbaşkanı Abdullah Gül'ün MİT Yasası'nda değişiklik yapan kanunu, bu
