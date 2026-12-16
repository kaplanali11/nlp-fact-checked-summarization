# K4 — NLI Güvenlik Denetçisi (`src/guardrail/`)

Özet cümlelerini kaynak metinle (öncül, hipotez) eşleştirip **entailment / neutral / contradiction**
kararı üretir. Neutral ve contradiction = şüpheli (halüsinasyon) → arayüzde kırmızı.

| Dosya | İş |
|---|---|
| `berturk_nli.py` | `FactCheckNLI`: HF NLI modeli, `verify_claim()` + toplu `predict_proba()` |
| `sentence_matcher.py` | Cümle bölme, çok ölçekli (1 ve 3 cümlelik) kaynak pencereleri + birleşik pencere, 256 token üst sınırı, `split_and_match()` |
| `retrieval.py` | **H9** Eşleştirme: `lexical` (varsayılan) / `bm25` / `semantic` (sentence-transformers) / `hybrid` |
| `verifier.py` | Karar motoru: eşikler, sayı koruması, varlık (özel isim) koruması |
| `pipeline.py` | `summarize_and_verify(k3_summarizer, text)` — K3 → K4 tek çağrı |
| `eval_nli.py` | **H8** [kanıt, özet] çiftlerinde doğruluk, P/R/F1, kalibrasyon (ECE), eşik taraması, XNLI-tr |
| `eval_retrieval.py` | **H9** retrieval hit@k karşılaştırması |
| `error_analysis.py` | **H10** uçtan uca hata analizi, kategori bazlı yakalama/yanlış alarm, K3 özetleri |
| `eval_k3.py` | K3 paketindeki hazır çıktılar üzerinde sadakat kıyası (zero-shot vs LoRA vs referans) |
| `calibrate.py` | Eşik kalibrasyonu: etiketleme şablonu üretir (`prepare`), etiketli CSV'den eşik seçer (`fit`) |
| `eval_calibration.py` | **H11** K3 çıktılarında uçtan uca P/R/F1 + Factuality Error Rate (guardrail'li/siz) |
| `metrics.py` | Bağımlılıksız metrikler |

Değerlendirme verisi: `data/guardrail_eval.json` (7 kaynak, 59 elle etiketli özet cümlesi, 12 hata kategorisi).
Raporlar: `reports/*.md|json`.

## Çalıştırma
```bash
pip install -r requirements.txt
python -m pytest tests -q                                  # model indirmez
python -m src.guardrail.eval_nli --xnli 600                # H8
python -m src.guardrail.eval_retrieval                     # H9
python -m src.guardrail.eval_calibration --retriever bm25 --splitter k4 --max-window-tokens 0   # H9 karşılaştırma
python -m src.guardrail.error_analysis --retriever hybrid --k3   # H10
python -m src.guardrail.eval_calibration                    # H11: P/R/F1 + FER (GPU önerilir)
```
(Windows/Mac: proje kökünden `python -m ...`; `python src/guardrail/x.py` göreli import yüzünden çalışmaz.)

## K5 için
```python
from src.guardrail import summarize_and_verify, GuardrailVerifier
out = summarize_and_verify(summarizer, text, verifier=verifier)   # verifier'ı st.cache_resource ile bir kez yarat
for r in out.report.results: r.ui_color, r.sentence, r.confidence, r.evidence, r.reason
# vurgu için [başla, bitir) karakter aralıkları (bulunamazsa None):
#   r.sentence_span -> out.report.summary içinde, r.evidence_span -> kaynak metin içinde
out.report.faithfulness_score
```
`streamlit run app/app.py` repo kökünü sys.path'e eklemez; `sys.path.insert(0, <repo kökü>)` gerekir.

## Varsayılan ayar (Hafta 11'den itibaren)
Model `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, entailment eşiği **0.20**, birleşik pencere 3,
sayı + varlık koruması açık. Gerekçe: `reports/model_comparison.md` ve `reports/calibration_eval.md`.
Hafta 8–10 sonuçları aşağıda eski model (ConvBERT, eşik 0.60) ile ölçüldü; yeni modelin değerleri yanda.

## Ölçülen sonuçlar (Hafta 8–10)
| Test | ConvBERT (eski, eşik 0.60) | mDeBERTa (yeni, eşik 0.20) |
|---|---|---|
| XNLI-tr test, rastgele 600 örnek, 3 sınıf | doğruluk **0.817**, ECE 0.079 | doğruluk 0.783, ECE 0.125 |
| Elle etiketli çiftler (n=59, 3 sınıf) | doğruluk 0.932, ECE 0.066 | doğruluk 0.814, ECE 0.092 |
| Uçtan uca halüsinasyon tespiti (n=59) | P/R/F1 = 1.0 (**kolay set, kanıt değil**) | P 1.000 · R 0.909 · F1 0.952 |
| Retrieval hit@1 (tek cümle pencere) | lexical 0.898 · semantic 0.857 · hybrid 0.878 |

## Bulgular (hata analizi)
1. **Uzun öncül NLI'yı seyreltir.** Kaynağın birebir kopyası olan bir cümle, 3 cümlelik pencerede
   entailment=0.574 (eşik 0.60 altı → yanlış alarm), tek cümlelik pencerede 0.92 aldı.
   Çözüm: çok ölçekli pencereler `(1, 3)`.
2. **K3 çıktısı çoğunlukla kaynağın ilk cümlesinin kopyası** (mT5-small zero-shot). "Doğrulanan oran" bu yüzden
   şişiyor; soyutlayıcı özet olmadığı için asıl zor vakalar henüz test edilmiyor. Fine-tune sonrası tekrar ölç.
3. **Gerçek halüsinasyon yakalandı:** K3, kaynakta olmayan "İstanbul Büyükşehir Belediyesi" ekledi → `neutral 0.75`, kırmızı.
4. K3 çıktısında `Üniversitesi , Tınaztepe ... duyurdu .` biçiminde boşluk artıkları var; `clean_summary` temizliyor.
5. Elle etiketli çift testinde 4 hata: "tüm yaş gruplarını kapsıyor" ve "sadece çevrim içi" (aşırı genelleme) ile
   "bir ay boyunca" (sözcükle yazılmış sayı) çelişki yerine *neutral* çıktı; bunlar uçtan uca testte yine de
   kırmızı kaldı (neutral de kırmızı). Yani model karışıklığı kullanıcıya yansımıyor, ama "çelişki" ile "kaynakta yok" ayrımı zayıf.

## K3 (mT5-small + LoRA) ile entegrasyon
```python
from src.summarization.inference import TurkishT5Summarizer      # models/k3_lora_adapter otomatik bulunur
from src.guardrail import GuardrailVerifier, summarize_and_verify
out = summarize_and_verify(TurkishT5Summarizer(), metin, verifier=GuardrailVerifier(), length_mode="orta")
```
`length_mode` = `kisa|orta|uzun`. Adaptörsüz (zero-shot) için `TurkishT5Summarizer(adapter_path="")`.
Hazır çıktılarla (model üretmeden): `python -m src.guardrail.eval_k3 --n 200`.

**K3 teslimatındaki eksikler (K3'e ilet):** (1) `adapter_path`/`length_mode` kodu pakette yoktu; `inference.py`'ye ben yazdım.
(2) Üç uzunluk modunun `generate()` parametreleri hiçbir yerde yok; `orta` için bulunan ayar 8 örnekte 5/8 birebir
tuttu, `kisa`/`uzun` TAHMİNDİR (`LENGTH_MODES`). (3) LoRA'nın `özetle: ` önekiyle eğitilmediği anlaşılıyor; ön ek kullanma.
(4) Tokenizer'ı adaptör klasörüne koymak gerekmez, taban modelden yüklenir (16 MB'lık `tokenizer.json` repoya alınmadı).

### K3 çıktılarının sadakati (eski model ConvBERT ile; n=80, retriever=lexical; `reports/k3_faithfulness.md`)
| Varyant | ort. sadakat | %95 GA | tamamen doğrulanan özet |
|---|---|---|---|
| Zero-shot (uzun) | 0.893 | [0.838, 0.941] | 0.812 |
| LoRA (uzun) | 0.919 | [0.863, 0.963] | 0.875 |
| Referans özet (`clean_summary`) | 0.493 | [0.389, 0.598] | 0.412 |

- LoRA 10 örnekte daha sadık, 5'te daha kötü, 65'te eşit. **Fark istatistiksel olarak anlamlı değil** (GA'lar neredeyse tamamen
  örtüşüyor); "LoRA sadakati artırdı" cümlesini raporda kurma. LoRA çıktıları ayrıca büyük oranda kaynaktan kopya, kopya
  zaten yüksek sadakat verir; soyutlama düzeyini ayrıca raporla.
- LoRA'nın kırmızı yakalanan cümlelerinde **gerçek halüsinasyonlar** var: "AK Parti Genel Başkanı Meral Akşener" (yanlış kişi/unvan),
  kaynakta olmayan şehir/medya eklemeleri (ör. Kocaeli/Gaziantep, ATV). (Real Madrid–Atletico örneği kaynak bozuk olduğu için
  elle etiketlemede 'belirsiz' sayıldı; kanıt olarak gösterme.)
- **Referans özetlerin %51'i kırmızı**: TR-News referansları kaynakta olmayan bilgi içeriyor ve bazı kaynaklar bozuk/kesik
  ("nca ( ), ...", "'de bir kadın ..."). Referans özet "gerçek doğru" kabul edilemez; sadakat metriğinde referans değil kaynak esas alınmalı.
- `kisa` modda cümle ortadan kesilebiliyor ("...düşüncelerimiz ve dualarımız"), `max_length` kısıtından.

## Hafta 11: K3 çıktılarında değerlendirme ve Factuality Error Rate
Ayrıntı: `reports/calibration_eval.md` (uçtan uca, gerçek pipeline), `reports/model_comparison.md` (4 model, gruplu 5-katlı CV),
etiketler `reports/etiketli_k3*.csv`. 359 benzersiz özet cümlesi kaynağa bakılarak etiketlendi: **318 sadık, 30 uydurma,
11 belirsiz (hariç)**; kaynakta birebir geçen 164 cümle otomatik 'sadık'. Etiketler Claude'a ait; `reports/insan_dogrulama_20.csv` ile doğrula.

| | Guardrail yok | Eski (ConvBERT, 0.60, sayı) | Yeni (mDeBERTa, 0.20, sayı+varlık+birleşik) |
|---|---|---|---|
| Halüsinasyon tespiti P / R / F1 (348 cümle) | – | 0.571 / 0.533 / 0.552 | **0.800 / 0.800 / 0.800** |
| FER, cümle (428 cümle) [%95 GA] | 7.7% [5.1, 10.4] | 4.3% [2.4, 6.4] | **1.5% [0.5, 2.8]** |
| FER, özet (255 özet) [%95 GA] | 12.2% [9.1, 15.2] | 6.3% [3.8, 8.5] | **2.4% [1.1, 3.7]** |
| Yanlışlıkla kırmızı yapılan doğru cümle | 0% | 3.5% | 1.5% |

- Model karşılaştırması (CV F1): mDeBERTa 0.800 · ConvBERT 0.615 · XLM-R-large 0.538 · BERTurk-NLI 0.517.
  Öneride yazan BERTurk en zayıfı; raporda model sapmasını bu tabloyla gerekçelendir.
- Eşik modele özgü: mDeBERTa 0.60'ta F1 0.43. CV'nin 5 katında da 0.20 seçildi.
- Bedel: el yazması bağımsız sette recall 1.00 → 0.91 ("Aşı ... ücretli" e=c=0.32 geçiyor).
- Kaçırılanlar ilişki hataları: rol/unvan/zaman/sayı-varlık eşleşmesi (6 FN'in 4'ünde e ≥ 0.95).
- Varlık koruması ve birleşik pencere bu veriye bakılarak tasarlandı; CV yalnız eşiği kapsar → sonuç biraz iyimser.
- İlk (eski) kalibrasyon raporu: `reports/calibration_report.md`.

## Hafta 9: K1 & K4 entegrasyonu (anlamsal eşleştirme + chunking)
K1'in `semantic_matcher.py` ve `chunker.py` modüllerinden alınanlar:
- **K1 cümle bölücü** (`src/utils/chunker.py` → `split_sentences_tr`): kaynak metin artık bununla bölünüyor
  (`GuardrailConfig.source_splitter="k1"`). Unvan, rütbe, adres kısaltmalarını daha geniş tanıyor
  (ör. "Eski Tuğg. Ahmet Kaya" artık tek cümle). Özet cümleleri yine K4 bölücüyle bölünüyor.
- **256 token pencere üst sınırı** (`max_window_tokens=256`, NLI modelinin kendi tokenizer'ıyla):
  tek başına aşan cümle alt parçalara bölünür, aşan çok cümleli pencere kısaltılır. NLI'da sessiz kırpmayı önler.
- **Türkçe BM25** (`retriever="bm25"`, b=0.75): seçilebilir seçenek; varsayılan değil.
- **Karakter aralıkları** (`SentenceResult.sentence_span` / `evidence_span`): K5'in özet cümlesini ve kanıtı
  vurgulaması için.

Alınmayanlar: K1'in e5 tabanlı `HybridSemanticRetriever`'ı (tek hybrid K4'ün `HybridRetriever`'ı) ve
256 tokenlik pasaj eşleştiricisi `SemanticPassageMatcher` (pencere yapısını ve 0.20 kalibrasyonunu bozar).

Uçtan uca karşılaştırma (348 etiketli K3 cümlesi, Colab T4, `reports/retrieval_k1k4_comparison.md`):
lexical 0.800 · e5 dense 0.800 · hybrid 0.787 · bm25 b=0.75 0.780 · semantic 0.774 · e5 hybrid 0.767 ·
bm25 b=0.15 0.746 (F1). K1 bölücü + 256 token koruması açık/kapalı her retriever'da aynı sonucu verdi
(359 cümlenin 44'ünde seçilen pencereler değişti, hiçbir karar değişmedi). Farklar 1-3 cümle; varsayılan lexical.
K1 raporundaki dolaylı metrik (TokR@6) b=0.15'i öne çıkarıyordu; asıl görevde b=0.75 daha iyi.

## Bilinen sınırlar (raporda yaz)
- Kalibrasyon etiketleri **Claude tarafından** hazırlandı (insan doğrulaması şart, bkz. Hafta 11 bölümü).
- **Değerlendirme seti küçük ve kolay**: 59 cümleyi biz yazdık, tek cümlelik iddialar, kısa kaynaklar. F1=1.0 kanıt
  değil; sayı koruması ablasyonu (açık/kapalı) bu sette fark göstermedi. Gerçek K3 çıktılarını etiketleyip
  (`--k3` şablonu) 100+ örnek topla; H11 Precision/Recall'u onunla raporla.
- 30 pozitif az: tek bir uydurma recall'ı 3.3 puan oynatıyor. Yeni bir örneklemle bağımsız doğrulama gerekli.
- Cümle bazlı NLI birden çok kaynak cümlesini birleştiren çıkarımlarda zayıf olabilir (`multi_sentence` kategorisi 1 örnek).
- Genel NLI doğruluğu (XNLI-tr) guardrail başarısını öngörmüyor: mDeBERTa XNLI'de ConvBERT'ten düşük, K3 çıktılarında açık ara iyi.
- Anlamsal retrieval bu sette sözcüksel yöntemi geçmedi; kaynaklar kısa olduğu için fark ölçülemiyor.
  Gerçek K3 verisindeki uçtan uca karşılaştırma için bkz. 'Hafta 9: K1 & K4 entegrasyonu'.
