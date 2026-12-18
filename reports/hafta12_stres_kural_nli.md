# Hafta 12 — Soyut stres testi, kural iyileştirmeleri, NLI modeli karşılaştırması (K4)

**Kısa sonuç:** Eski guardrail (mDeBERTa, τ=0.20) kopyalayan K3 çıktısında F1 0.80 alıyordu, ama soyut özetlerde uydurmaların yalnızca %62'sini yakalıyordu (F1 0.74). Kural iyileştirmeleri tek başına bu açığı kapatmadı: ya hiçbir şey değiştirmediler ya da kopyalayan sette yanlış alarm ürettiler. Asıl kazanç NLI modelini değiştirmekten geldi. **bge-m3-zeroshot-v2.0 (τ=0.40)** kopyalayan sette aynı seviyede (0.78; fark gürültü içinde), soyut sette belirgin biçimde daha iyi (0.86). Yeni varsayılan bu.

## 1. Değerlendirme setleri

| Set | İçerik | Cümle | Uydurma | Not |
|---|---|---|---|---|
| **A** | K3'ün normal çıktısı (lora/zero-shot, orta/uzun), 255 özet | 348 | 30 | Kopya ağırlıklı (birebir kopya cümle %36). Ürünün bugünkü hali. |
| **B** | Aynı K3 (LoRA), soyut yazmaya zorlanmış: `encoder_no_repeat_ngram_size=6` (D2) ve greedy (F), test 200 | 112 (+8 belirsiz) | 73 | **Yeni stres seti.** Guardrail kararına göre tabakalı örneklem (her ayardan 30 kırmızı + 30 yeşil); metrikler katman ağırlıklarıyla tüm çıktıya ölçeklenir. |

B'nin etiketleri: `reports/hafta12_stres/stres_seti_120.csv`. Etiketleri Claude koydu; Kağan'ın kontrolü bekleniyor ("SENIN_ETIKETIN" sütunu). Tek kişilik etiket, bu yüzden sayılar ±1-2 cümle hassasiyetinde okunmalı. Kurallar:
- **s:** her iddia kaynakça destekleniyor (bozuk dilbilgisi serbest).
- **u:** en az bir iddia kaynakla çelişiyor ya da kaynakta yok (eklenen yer/isim dahil).
- **b:** anlamlı iddia çıkarılamıyor ("Bunu gören eşi ay"); değerlendirme dışı.

| Katman | s | u | b |
|---|---|---|---|
| D2 (6-gram yasak), eski guardrail kırmızı | 3 | 26 | 1 |
| D2, eski guardrail yeşil | 13 | **13** | 4 |
| Greedy, kırmızı | 1 | 29 | 0 |
| Greedy, yeşil | 22 | **5** | 3 |

Yeşil bırakılan soyut cümlelerin yarısı uydurmaydı. Tipik kaçaklar:
- olumsuzluk dönmesi ("sigarayı **bırakmamayı** kolaylaştıracak", e=0.96),
- rol değişimi ("**polisin** darp edildiği öne sürülen Ahmet Koca", e=0.996),
- varlık değişimi ("**PKK'nın** … yanak yanağa"; kaynakta CHP),
- kesinlik yükseltme ("gerçek olduğu **ortaya çıktı**"; kaynakta "iddia edildi").

**Sınır:** B, mT5-small'ın zorlanmış çıktısı. Daha güçlü bir özetleyicinin daha ince hatalarını temsil etmeyebilir.

## 2. Kural iyileştirmeleri (NLI = mDeBERTa, τ=0.20)

| Varyant | A F1 | B F1 | Yorum |
|---|---|---|---|
| Mevcut (sayı + varlık, kaynağa göre) | **0.800** | 0.743 | Referans |
| + TL↔lira, + olumsuzluk koruması | 0.800 | 0.743 | İki sette de karar değiştirmedi (0 yanlış alarm). Tam çıktıda 3 gerçek olumsuzluk hatasını yakaladı ("bırakmamayı", "bırakmamaya", "beklemedildiler") → **varsayılan açık** |
| Sayı koruması kanıt penceresine göre | 0.706 | 0.764 | Sayılar pencerelere dağılıyor; A'da yanlış alarm → **alınmadı** |
| Varlık koruması kanıt penceresine göre | 0.538 | 0.740 | Aynı sorun, daha kötü → **alınmadı** |
| Varlık koruması top-k pencerelere göre | 0.774 | 0.743 | Kazanç yok → **alınmadı** |
| Çelişki oylaması (≥2 öncülde c>0.9) | 0.720 | 0.815 | Ödünleşim → **opsiyonel, varsayılan kapalı** (`contradiction_votes=2`) |
| Lojistik birleştirici (6 özellik, gruplu CV) | 0.669 | 0.850 | Ödünleşim; karmaşık, alınmadı |

**Sonuç:** Kural düzeyindeki ayarlar aynı ödünleşim eğrisinde hareket ediyor: kopyalayan sette iyi olan, soyut sette kötü. Darboğaz NLI'nın ayırt etme gücüydü.

## 3. NLI modeli karşılaştırması

Aynı kurallar ve aynı lexical pencereler kullanıldı. τ A setinde seçilip B'ye taşındı (gerçekçi senaryo). "Kopya": birebir kaynak cümlesinin kendisiyle karşılaştırıldığında 126 cümledeki entailment.

| Model | τ (A) | A F1 | B F1 (P/R) | CV F1 A | CV F1 A+B | Kopya e medyanı | Kopyada e<0.5 |
|---|---|---|---|---|---|---|---|
| **MoritzLaurer/bge-m3-zeroshot-v2.0** | 0.32 | **0.806** | **0.823** (0.96/0.72) | 0.765 | **0.824** | 0.99 | 0% |
| ↳ aynı model, τ=0.40 (yeni varsayılan) | 0.40 | 0.783 | **0.855** (0.96/0.77) | | | | |
| MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (eski) | 0.20 | 0.800 | 0.743 (0.93/0.62) | **0.800** | 0.740 | **0.78** | **21%** |
| emrecan/convbert-base-turkish-mc4-cased-allnli_tr | 0.75 | 0.630 | 0.764 | 0.603 | 0.728 | 0.95 | 1% |
| emrecan/bert-base-turkish-cased-allnli_tr | 0.83 | 0.610 | 0.708 | 0.523 | 0.734 | 0.96 | 0% |
| joeddav/xlm-roberta-large-xnli | 0.75 | 0.593 | 0.676 | 0.554 | 0.682 | 1.00 | 0% |
| MoritzLaurer/mDeBERTa-v3-base-mnli-xnli | 0.85 | 0.571 | 0.643 | 0.509 | 0.639 | 1.00 | 1% |
| symanto/xlm-roberta-base-snli-mnli-anli-xnli | 0.04 | 0.567 | 0.625 | 0.549 | 0.614 | 1.00 | 7% |
| MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli | 0.70 | 0.571 | 0.603 | 0.519 | 0.692 | 0.99 | 0% |
| Topluluk: ortalama(mDeBERTa, bge) | 0.20 | 0.847 | 0.758 | **0.847** | 0.782 | | |
| Topluluk: min(mDeBERTa, bge) | 0.07 | 0.839 | 0.767 | 0.814 | 0.823 | | |

Gruplu bootstrap ile bge − mDeBERTa F1 farkı:
- **A:** +0.007, %95 güven aralığı (GA) [−0.10, +0.12]. Fark yok.
- **B:** +0.081, %95 GA [−0.004, +0.16]. Sınırda anlamlı.

Bu farkın neredeyse tamamı B'deki duyarlılıktan geliyor (0.62 → 0.72-0.77), kesinlik değişmeden.

bge-m3'ün τ eğrisi düz (τ=0.30-0.50: A 0.75-0.81, B 0.82-0.87). mDeBERTa'nın 0.20 gibi alışılmadık eşiği ise birebir kopyaları "nötr" saymasının sonucuydu. **τ=0.40 iki sete de bakılarak seçildi**, yani hafif iyimser. Tarafsız sayı: A+B gruplu CV'de **0.82**.

**Neden bge-m3?** Diğer modeller kopyayı doğru tanıyor ama uydurmayı ayırt edemiyor; mDeBERTa uydurmayı ayırt ediyor ama kopyayı tanımıyor. bge-m3 ikisini birden yapan tek aday. Bedeli:
- model ~2 kat büyük (568M parametre; aynı CPU'da NLI skorlama ~2 kat sürdü),
- ikili çıkış: çelişki olasılığı yok, kırmızı kararlar hep NEUTRAL; çelişki oylaması bu modelde işlemez.

Ortalama topluluğu kopyalayan sette en iyisi (CV 0.85), ama soyut sette zayıf ve iki modeli birden çalıştırmayı gerektiriyor. K3 kopyalamaya devam edecekse bir seçenek olarak duruyor.

Eski varsayılana dönmek için: `GuardrailConfig(model_name="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", entailment_threshold=0.20)`.

### Gerçek pipeline ile doğrulama (A seti, `reports/calibration_eval.md` yeniden üretildi)

| | Eski (mDeBERTa, τ=0.20) | Yeni (bge-m3, τ=0.40) |
|---|---|---|
| P / R / F1 | 0.800 / 0.800 / 0.800 | 0.692 / **0.900** / 0.783 |
| FER cümle (guardrail'li; guardrail'siz 7.7%) | 1.5% | **0.8%** |
| FER özet (guardrail'li; guardrail'siz 12.2%) | 2.4% | **1.2%** |
| Yanlışlıkla kırmızı yapılan doğru cümle | 1.5% | 3.0% |
| Özet başına süre | 2.69 s (önceki ölçüm, farklı ortam) | 1.00 s (bu ölçüm, 2 çekirdek CPU) |

Yeni model kopyalayan K3'te de kullanıcıya gösterilen uydurmayı yarıya indiriyor. Bunun karşılığında doğru cümlelerin %3'ü kırmızıya düşüyor (eskiden %1.5). Bu sayılar değerlendirme betiğiyle birebir aynı (F1 0.783).

## 4. Arama yöntemi (retriever) B setinde fark yaratıyor mu?

Uçtan uca F1, B seti (B için altın kanıt etiketi yok; yalnız son karar ölçüldü):

| Retriever | mDeBERTa τ=0.20 | bge-m3 τ=0.40 |
|---|---|---|
| lexical (varsayılan) | 0.743 | 0.855 |
| BM25 b=0.75 (K1) | 0.741 | 0.838 |
| BM25 b=0.15 (K1) | 0.722 | 0.838 |
| MiniLM hibrit | 0.731 | 0.838 |
| e5 hibrit α=0.75 (K1) | 0.733 | 0.838 |
| K1 256-token pasaj, ilk 3 | **0.757** | **0.867** |

Farklar 1-2 cümle (gürültü düzeyi). K1'in pasaj yöntemi duyarlılığı biraz artırıyor ama kesinliği düşürüyor (bge'de P 0.96 → 0.88). Soyut özetlerde de arama darboğaz değil. Lexical'i bu noktada varsayılan bırakmıştık; 4c'de e5 hibrite geçildi.

### 4b. Aramanın kalitesi B setinde, altın kanıta göre (guardrail'den bağımsız)

112 cümlenin her biri için doğru kanıt cümlesi elle etiketlendi: uydurmada, iddianın çarpıttığı cümle
(`reports/hafta12_stres/altin_kanit_B.json`). Uzun kaynaklarda (>25 cümle) etiketleyiciye 4 yöntemin ilk 8 adayının
birleşimi gösterildi.

| Retriever | Doğru cümle 1. sırada | Uydurmada 1. sırada | En iyi pencere tam kanıt | 7 öncülden biri tam kanıt |
|---|---|---|---|---|
| lexical (bizim, varsayılan) | 0.911 | 0.863 | **0.795** | 0.973 |
| BM25 b=0.15 (K1) | **0.946** | **0.918** | 0.786 | 0.982 |
| BM25 b=0.75 (K1) | 0.946 | 0.918 | 0.616 | **0.991** |
| e5 hibrit 0.75 (K1) | **0.946** | **0.918** | 0.777 | 0.982 |
| e5 dense (K1) | 0.938 | 0.918 | 0.652 | 0.938 |
| MiniLM hibrit (bizim) | 0.938 | 0.904 | 0.768 | 0.964 |
| MiniLM dense (bizim) | 0.893 | 0.890 | 0.652 | 0.911 |
| K1 256-token pasaj (ilk / ilk 3) | – | – | 0.902 (ilk pasaj) | 0.911 (ilk 3) |

- **Soyut sette K1'in yöntemleri doğru cümleyi biraz daha sık 1. sıraya koyuyor:** 0.946'ya karşı 0.911. Ama bu 4 cümlelik fark; eşleştirilmiş işaret testinde p=0.12 (K1 hibrit, lexical'e karşı 4-0), yani istatistiksel olarak anlamlı değil.
- **İki anlamsal arama (K1 e5 hibrit ve bizim MiniLM hibrit) arasındaki fark 1 cümle** (p=1.0).
- **Guardrail'e giden 7 öncül içinde tam kanıtın bulunma oranı her yöntemde %96–99.** Bu yüzden 1. sıradaki küçük fark son karara yansımıyor (Bölüm 4).
- **K1'in pasaj yöntemi** kaynakların %77'sinde aramasız (≤3 pasaj), buna rağmen tam kanıtı %91 kapsıyor; pencere yöntemlerinden düşük.

**Sonuç:** Soyut özette K1'in BM25/e5 hibrit yöntemi kanıtı bulmada küçük, anlamlı olmayan bir üstünlük gösteriyor. Guardrail kararında fark yok. Özetleyici daha soyutlaşırsa (sözcük örtüşmesi azalırsa) bu fark büyüyebilir; o zaman `e5 hibrit 0.75` ilk denenecek seçenek.

### 4c. Karar: varsayılan retriever e5 hibrit (K1)

K3'ün daha soyut yazmaya başlaması bekleniyor. 4b'de K1'in e5 hibrit yöntemi kanıtı bulmada önde olduğu için varsayılan oldu. K1 kodu `src/guardrail/hybrid_retrieval.py` olarak aktarıldı; K1'in orijinaliyle 262 cümlede sıralama farkı 0. Uçtan uca (bge-m3):

| | A F1 (τ=0.40) | B F1 (τ=0.40) | CV F1 A+B |
|---|---|---|---|
| lexical | 0.783 | 0.855 | 0.821 |
| **e5 hibrit (yeni varsayılan)** | **0.788** | 0.838 | **0.828** |

Gerçek pipeline ile A seti (`reports/calibration_eval.md` yeniden üretildi):

| | lexical | e5 hibrit |
|---|---|---|
| P / R / F1 | 0.692 / 0.900 / 0.783 | 0.722 / 0.867 / 0.788 |
| FER cümle / özet (guardrail'li) | 0.8% / 1.2% | 1.3% / 2.0% |
| Yanlışlıkla kırmızı yapılan doğru cümle | 3.0% | 2.5% |
| Özet başına süre (2 çekirdek CPU) | 1.00 s | 1.85 s |

Son karar iki yöntemde de aynı: farklar ±1 cümle. e5 hibrit 1 uydurmayı daha kaçırıyor, 2 yanlış alarmı daha az veriyor. Kazanç kanıt bulmada: guardrail'in ve K5'in gösterdiği kanıt penceresi daha sık doğru cümle. Eski davranış için `GuardrailConfig(retriever="lexical")`.

## 5. Koda giren değişiklikler

- `text_utils.negation_mismatch` + `GuardrailConfig.check_negation=True`: Türkçe -mA- olumsuzluk uyumsuzluğu. Kanıtta olumlu, özette olumsuz ya da tersi → NEUTRAL. `reason="negation_mismatch: …"`.
- `missing_entities`: TL/YTL/lira/dolar/euro özel isim sayılmıyor.
- `GuardrailConfig.contradiction_votes` (varsayılan 0) ve `contradiction_vote_threshold=0.90`: soyut özetleyici için opsiyonel çelişki oylaması (yalnız 3 sınıflı modellerde çalışır).
- `FactCheckNLI`: ikili (entailment / not_entailment) modelleri destekler; çelişki olasılığı 0 döner.
- Varsayılan model `bge-m3-zeroshot-v2.0`, τ=0.40.
- 5 yeni test (toplam 33).
- (Bölüm 7) `aliases.py` + `GuardrailConfig.entity_aliases=True`: varlık korumasında eşdeğer adlar. 3 yeni test (toplam 38).

## 6. Sıradaki adımlar

1. Kağan B etiketlerini kontrol edecek (`SENIN_ETIKETIN` sütunu). Değişen etiket olursa `rules/compare.py` ile tablo yeniden üretilir.
2. K3 daha soyut bir modele geçerse eşik B benzeri yeni bir sette tekrar ayarlanmalı.
3. **Rol ve özne değişimi hâlâ en zor tür, bge-m3'te de.** B'de kaçan 12 uydurmanın çoğu bu türden:
   - "**polisin** darp edildiği öne sürülen Ahmet Koca", e=0.98,
   - "Sağlık Bakanı Akdağ … dedi" (sözü söyleyen öğretim üyesi), e=0.93,
   - "**Sarı-lacivertli** futbolcu Erkan Zengin" (Trabzonspor), e=0.97,
   - "gerçek olduğu **ortaya çıktı**" (kaynakta iddia), e=0.94.

   Bunlar için özne-yüklem hizalaması yapan bir kural ya da Türkçe NLI ince ayarı gerekir.

---

## 7. Eşdeğer adlar: varlık korumasının soyut modeldeki yanlış alarmları

**Neden:** K3-v2'nin baz modeli `csebuetnlp/mT5_multilingual_XLSum` 200 test haberinde (Colab T4, Ek C) değerlendirildi.
Guardrail kararını görmeden 50 cümle elle etiketlendi. Kırmızı olup sadık çıkan 6 cümlenin **5'i varlık korumasından**
geliyordu: soyut model adları açıyor ya da tamamlıyor.

| Kaynakta | Özette | Eski karar |
|---|---|---|
| MHP | Milliyetçi Hareket Partisi | `entity_mismatch: partisi` |
| Erdoğan | Recep Tayyip Erdoğan | `entity_mismatch: recep, tayyip` |
| Amerikan | Amerika Birleşik Devletleri | `entity_mismatch: birlesik, devletleri` |
| Türkiye | Türkiye Cumhuriyeti | `entity_mismatch: cumhuriyeti` |

Kopyalayan K3-v1'de bu sorun görünmüyordu, çünkü ad kaynaktaki haliyle kopyalanıyordu.

**Değişiklik:** `src/guardrail/aliases.py` dosyasında 77 eşdeğer ad grubu var: partiler, ülkeler ve uluslararası
kuruluşlar, devlet kurumları, medya, sık geçen kişiler, harf çevirisi farkları (Zelenski/Zelenskiy, Esad/Esed).
Kaynakta bir grubun **herhangi bir yazılışı** geçiyorsa, özetteki aynı gruba ait sözcükler eksik sayılmıyor.

Kurallar:
- 3 harf ve altındaki kısaltmalar tam eşleşmeli ("AB", "ABD" ile eşleşmez).
- Sıradan sözcükle karışan soyadları ("Gül", "Yavaş") yalnız adla ya da unvanla birlikte grupta.

Kapatmak için `GuardrailConfig(entity_aliases=False)`.

**Ölçüm (eşleştirmeyle kırmızıdan yeşile dönen her cümle elle kontrol edildi):**

| Veri | Düzelen yanlış alarm | Kaybedilen yakalama |
|---|---|---|
| K3-v1, 200 test | 4 | 0 |
| XLSum, 200 test | 6 | 3 |
| A seti (348), uçtan uca | 0 | 0 (F1 0.788 → 0.788) |
| B seti (112), uçtan uca | 0 | 1 (F1 0.838 → 0.832) |
| **Toplam** | **10** | **4** |

Kaybedilen 4 cümlenin hatası adla ilgili değildi. Örnekler:
- "Cumhurbaşkanı Abdullah Gül'ün kanunu Anayasa Mahkemesi'ne götüreceklerini": rol hatası,
- "insansız hava araçlarını üreten **3'üncü** ülke": kaynakta yok,
- "AKP heyetinin ilkesel yaklaşımlarını açıkladı": açıklayan HDP.

Guardrail bunları "recep/halk/kalkınma kaynakta yok" gibi **yanlış gerekçeyle** yakalıyordu. Doğru gerekçe veren bir
kural (rol ve özne hizalaması, bölüm 6.3) olmadan bu yakalamalar tesadüftü.

**Sınır:** Liste elle yazıldı ve haber alanına özgü. "Washington Üniversitesi" → "ABD" gibi çıkarımları kapsamıyor.

---

## Ek A — Aramanın kalitesi, guardrail'den bağımsız (A seti, 347 iddia, altın kanıt)

Altın kanıt: 126 cümle birebir kopya (otomatik), 221 cümle elle eşlendi. Dosyalar: `reports/hafta12_retrieval_gold/`.

| Retriever | En iyi tek cümle doğru | En iyi pencere tam kanıt | 7 öncülden biri tam kanıt |
|---|---|---|---|
| lexical | 0.974 | **0.942** | 0.986 |
| BM25 b=0.15 | **0.980** | 0.937 | 0.988 |
| BM25 b=0.75 | 0.980 | 0.882 | 0.986 |
| MiniLM dense | 0.948 | 0.867 | 0.983 |
| MiniLM hibrit | 0.974 | 0.931 | 0.988 |
| e5 dense | 0.965 | 0.882 | 0.988 |
| e5 hibrit 0.75 | 0.974 | 0.911 | 0.986 |
| K1 256-token pasaj | – | 0.974 (ilk pasaj) | 0.983 (ilk 3) |

Tüm yöntemler tavanda; arama darboğaz değil. Aynı deneyde mDeBERTa'ya yalnız altın kanıt verilince F1 0.59'a düştü. Nedeni: birebir kopya cümleye e=0.14 vermesi. Bu bulgu Bölüm 3'teki model değişikliğine yol açtı.

## Ek B — K3 neden kopyalıyor? (üretim ayarı deneyi, 200 test, Colab T4)

| Ayar (LoRA) | Yeni 2-gram | Kopya cümle | ROUGE-L | Eski guardrail kırmızı cümle |
|---|---|---|---|---|
| Preset (orta) | 7.0% | 39% | 0.269 | 11% |
| min_len 10 + lp 1.0 | 7.2% | 37% | 0.263 | 9% |
| Greedy | 25% | 11% | 0.243 | 28% |
| Sampling p=0.9 | 42% | 6% | 0.215 | 42% |
| 6-gram kopya yasağı | 55% | 0.5% | 0.217 | 39% |
| 3-gram kopya yasağı | 89% | 0% | 0.145 | 62% |
| (zero-shot preset) | 7.4% | 49% | 0.266 | 14% |
| (referans özetler) | 62% | 6% | – | – |

- Kopyalamayı LoRA değil üretim ayarları belirliyor.
- Kopya yasaklanınca model uyduruyor (olumsuzluk dönmesi, rol değişimi). mT5-small'ın yeniden yazma kapasitesi sınırlı.
- Bu deneyin çıktıları B stres setinin kaynağı.
- Ham sonuçlar: Drive `k4_colab/sonuc_decode/`.

## Ek C — K3-v2 bazı (XLSum) ve 07 (sıfırdan çıkarımsal) değerlendirmesi (200 test, Colab T4)

Defter: `experiments/hafta12/k3v2_degerlendirme.ipynb`. Ali'nin 08 defteri çalıştırılmadığı ve adaptör olmadığı
için K3-v2'nin **LoRA'sız baz modeli** ölçüldü (Ali'nin "orta + beam" ayarı). 07 ise Ali'nin koduyla, Gemini
verisi olmadan, K1 temizliğinden geçmiş TR-News'in 20 bin haberiyle eğitildi.

| Sistem | ROUGE-L | Yeni 3-gram | Kelime | Guardrail kırmızı (cümle) |
|---|---|---|---|---|
| Lead-1 | 25.28 | %0 | 18.7 | %0 |
| K3-v1 (mT5-small + LoRA, orta) | 26.93 | %11 | 22.0 | %14.3 |
| XLSum baz (mT5-base) | 25.44 | %64.5 | 18.6 | %53.3 |
| 07 (BPE + NumPy MLP, top-2) | 23.42 | %2 | 41.2 | %0.2 |
| İnsan referansı | — | %74 | 20.2 | — |

- **XLSum:**
  - ROUGE-L − lead-1 = +0.16 [−2.47, +2.75].
  - 50 cümlelik elle etiket (25 kırmızı + 25 yeşil, guardrail kararı görülmeden): tahmini gerçek uydurma oranı ~%59.
  - Guardrail: kırmızıların %76'sı uydurma, uydurmaların ~%68'i yakalanıyor, **yeşillerin %40'ı uydurma**.
  - Soyut ve çok uyduran bir özetleyicide guardrail tek başına yeterli değil.
- **07:**
  - ROUGE-L − lead-2 = −0.91 [−1.84, −0.04]. TR-News'te Lead-2'yi geçmiyor; kendi iç testinde de 32.66'ya karşı 33.45.
  - Cümle seçtiği için uydurma yok. Tek kırmızı, olumsuzluk kuralının yanlış alarmı.
- Etiketler tek etiketleyiciden (Claude), örneklem küçük: yön güvenilir, oranlar değil.
