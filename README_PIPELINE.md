# Türkçe haber özetleme ve kaynak kontrolü

Bu dalda ortak giriş noktası `src/pipeline.py`. K5 haber metnini ve seçilen modelleri gönderir. Her modelin özeti ve K4 raporu hazır olduğunda arayüz o sonucu gösterebilir. Bağlantı yerine haberin düz metnini kullanın.

## Kurulum

Proje kökünde, Windows PowerShell ile çalıştırın. Python 3.12 ile test edildi.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-pipeline.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.pipeline --check
.\.venv\Scripts\python.exe -m src.pipeline --demo --models textrank --no-verify
.\.venv\Scripts\python.exe -m src.pipeline --demo --models textrank v1 --length kisa
```

Bu dosya hem `src.pipeline` hem de Streamlit arayüzü için gereken paketleri kurar.

`--check` yerel K3 dosyalarının varlığını ve adaptörün baz model adını denetler. Model yüklemez. İnternet erişimini, K4'ü ve ağırlıkların içeriğini test etmez. Testler için büyük model indirmek gerekmez. İlk gerçek çalıştırmada Hugging Face üzerinden ilgili baz model ve doğrulama modelleri indirilir. Bellek sınırlıysa modelleri tek tek, ayrı süreçlerde çalıştırın.

## Sıfırdan klonlayanlar için

Model ağırlıkları Git'te tutulmaz (`models/` klasörü `.gitignore` içinde). Kodu klonlamak tek başına yeterli değildir. Yeniden eğitim gerekmez, ancak aşağıdaki dosyalar elle yerleştirilmelidir. Dosyaları ekipten (K3 paketleri) alın.

1. Kodu alın ve paketleri kurun:

   ```powershell
   git clone https://github.com/kaplanali11/nlp-fact-checked-summarization
   cd nlp-fact-checked-summarization
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-pipeline.txt
   ```

2. Model dosyalarını yerleştirin:

   | Model | Gerekli dosyalar | Kaynak | Hedef klasör |
   | --- | --- | --- | --- |
   | V1 | `adapter_config.json`, `adapter_model.safetensors` | K3 V1 paketi | `models/k3_v1_lora_adapter/` |
   | V2 | `adapter_config.json`, `adapter_model.safetensors` | K3 V2 paketi (`k3_v2_mt5base_handoff.zip`) | `models/k3_v2_lora_adapter/` |
   | From Scratch | `vocab.json`, `idf.json`, `model_mlp.npz` | K3 From Scratch çıktıları | `models/from_scratch/` |
   | TextRank | — | gerekmez | — |

   From Scratch dosyaları yoksa model bir kez eğitilebilir (CPU'da yaklaşık 10 dakika):

   ```powershell
   .\.venv\Scripts\python.exe -m src.utils.cleaning --output-dir data
   .\.venv\Scripts\python.exe -m src.from_scratch.train_from_scratch --k1-csv data/train_clean.csv --max-rows 20000 --vocab-size 5000 --hidden 32 --epochs 150 --out-dir models/from_scratch
   ```

3. Kontrol edin. `--check` her model için `ok` döndürmelidir. Eksik dosya varsa adını yazar.

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -q
   .\.venv\Scripts\python.exe -m src.pipeline --check
   ```

4. Arayüzü açın. Tarayıcıda `http://localhost:8501` açılır.

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/app.py
   ```

İlk çalıştırmada baz modeller ve doğrulama modelleri Hugging Face'ten indirilir (toplam yaklaşık 6–7 GB, bir kez). GPU önerilir. CPU'da V2 ve V2 Best-of-4 özet başına dakikalar sürebilir.

## Model seçimi ve dosyalar

| Anahtar | Yöntem | Yerel klasör | Ortam değişkeni |
| --- | --- | --- | --- |
| `textrank` | K2 cümle seçimi | Gerekmez | — |
| `from_scratch` | K3 BPE + NumPy MLP ile cümle seçimi | `models/from_scratch/` | `K3_SCRATCH_DIR` |
| `v1` | K3 LoRA, `ozcangundes/mt5-small-turkish-summarization` | `models/k3_v1_lora_adapter/` | `K3_V1_DIR` |
| `v2` | K3 LoRA, `csebuetnlp/mT5_multilingual_XLSum` | `models/k3_v2_lora_adapter/` | `K3_V2_DIR` |
| `v2_best4` | V2 ile dört aday üretimi ve K4 destekli sıralama | V2 ile aynı | `K3_V2_DIR` |

- V1 ve V2 paketlerinde iç klasörün adı aynı olabilir. Her birinin `k3_lora_adapter/` **içeriğini** uygun ayrı klasöre koyun. `adapter_config.json` ve `adapter_model.safetensors` doğrudan o klasörde olmalı. Alternatif olarak ilgili ortam değişkenini açılmış adaptör dizinine ayarlayın.
- From Scratch için aynı eğitimden gelen `vocab.json`, `idf.json` ve `model_mlp.npz` gerekir. Ağırlıklar Git dışında tutulur. Değiştirdikten sonra çalışan süreci yeniden başlatın.
- Eksik adaptörle otomatik zero-shot çalıştırılmaz. İlgili satır hata verir, diğer modeller devam eder.
- `kisa`, `orta`, `uzun` K3'ün üretim profilleridir. TextRank ve MLP için varsayılan hedefler sırasıyla 1, 2, 3 cümledir. Bu iki yöntemde `sentence_count` ile değiştirebilirsiniz. Başlık (`title`) MLP'ye iletilir.
- V1 ve V2 için `strategy` seçenekleri `beam`, `greedy`, `sampling` ve `beam_no_copy`. `v2_best4` her zaman beam kullanır, tekrarları çıkarır ve K3'ün sayı, kaynak desteği ve özgünlük puanlarıyla sıralar. K4 gerekir. Tek parçada kazananın mevcut raporu kullanılır.

## K5 için kullanım

```python
from src.pipeline import iter_pipeline, model_status

haber = "İzmir'de bir kütüphane açıldı. Kütüphanede 12 bin kitap bulunuyor."
secim = ["textrank", "v1"]
for row in iter_pipeline(haber, models=secim, length="orta"):
    if not row["ok"]:
        print(row["model"], row["error"])
        continue
    if row["chunking"] and row["chunking"]["lead_only"]:
        print("Özet yalnızca haberin ilk bölümünden üretildi.")
    print(row["model"], row["summary"], row["elapsed_s"])
    report = row["report"]
    if report:
        print(f"Kaynak desteği {report['faithfulness_score']:.0%}")
        for item in report["results"]:
            print(item["sentence"], item["ui_color"], item["evidence"])
```

`model_status()` ile yerel eksikleri gösterebilirsiniz. `iter_pipeline` sırayla çalışır ve seçilen her farklı model için bir sözlük üretir. `run_pipeline` tüm satırları liste olarak döndürür. Boş metin ve geçersiz seçim için `ValueError` yakalayın. Bir modelde hata varsa `ok=False` gelir. Doğrulama kapalıysa `report=None` gelir. Bu iki durumda doğrulanmış etiketi göstermeyin.

K4 varsayılan olarak E5 + BM25 ile kanıt arar ve `MoritzLaurer/bge-m3-zeroshot-v2.0` ile değerlendirir. `faithfulness_score` destekli cümlelerin oranıdır (0–1). `n_hallucinated` işaretlenen cümle sayısıdır. Kırmızı, kaynak desteğinin yetersiz görüldüğünü belirtir. Tek başına yanlış bilgi kanıtı değildir. `results` içinde cümle, karar, güven, kanıt ve varsa kural gerekçesi bulunur.

`reference` verilirse `metrics` içinde tek özet için ROUGE-1/2/L ve BLEU (0–1) hesaplanır. Aksi halde `metrics=None`. Toplu karşılaştırmada K2'nin `compare_models.py` aracını kullanın. `candidates` tek parçalı Best-of-4 çağrısında benzersiz adayları taşır. Bu listede K3'ün `nli_faithfulness` alanı 0–100 ölçeğindedir.

## K1 entegrasyonu

`src.pipeline` artık K1'in `clean_text` fonksiyonunu çağırır. HTML etiketleri, bağlantılar, e-posta adresleri ve gereksiz boşluklar temizlenir. Temizlemeden sonra metin boşsa kullanıcıdan haber metni istenir. Tek cümlelik haberler geçerlidir. Başlık ve varsa referans özet de temizlenir. Eğitim verisi indirilmez.

TextRank ve From Scratch temizlenmiş haberin tamamını alır. V1, V2 ve V2 Best-of-4 için K1'in `SentenceChunker` sınıfı ilgili modelin tokenizer'ı ile çalışır. Giriş bütçesi özel tokenlar dahil 1024'tür. Normalde cümle bütünlüğü korunur. Tek başına bütçeyi aşan cümle gerekirse bölünür.

| Seçim | Davranış |
| --- | --- |
| `lead` (varsayılan) | K1'in haberler için önerdiği ayar. Metin sığarsa tümü, sığmazsa yalnızca baştaki ilk parça özetlenir. |
| `all` | Tüm parçalar örtüşme olmadan sırayla özetlenir. Birebir tekrar eden parça özetleri çıkarılır. Uzunluk hedefi her parçaya uygulanır. |

K4 nihai özeti her iki modda da temizlenmiş **tam haber** üzerinden kendi kanıt arama yöntemiyle denetler. Best-of-4 tek parçada adayları tam haberle denetler. Çok parçalı kullanımda önce her parçada yerel seçim yapılır, sonra birleştirilmiş özet haberin tamamıyla tekrar denetlenir. Çok parçalı sonuçlarda `candidates` boş kalır.

K5 için `row["chunking"]` mT5 çıktılarında `mode`, `part_count`, `token_counts`, `max_tokens` ve `lead_only` içerir. Diğer modellerde değeri `None` olur. `lead_only` doğruysa arayüzde özetin haberin başından üretildiğini belirtin. `part_count` modele gönderilen parça sayısıdır. `chunker(text, tokenizer, limit)` parametresi verilirse özel fonksiyon önceliklidir.

```python
from src.pipeline import run_pipeline
rows = run_pipeline(haber, ["v1", "v2"], length="kisa", chunk_mode="all")
```

Proje kökünde, UTF-8 haber dosyanızın yolunu vererek deneyin.

```powershell
python -m src.pipeline --file haber.txt --models v1 --length kisa --chunk-mode all
python -m src.utils.chunker --self-test --model dummy
```

## Sürüm kapsamı

Taban `main@30a8f25`. K2 `feature/baseline-rouge@bdb4fcb` birleştirildi. K3 `feature/summarizer-t5@33a4c6c` ve K4 `feat/guardrail@6d2b10b` dallarından çalıştırma için gereken kaynak dosyalar alındı. K3'ün eğitim kodu (`src/summarization/train.py`, `src/from_scratch/`) ve defterleri `33a4c6c` ile aynıdır. Ağırlıklar Git dışında tutulur. K4'ün kendi `src/guardrail/pipeline.py` dosyası korundu. K1'in `feature/data-pipeline@95555a9` dalından Melih'in `src/utils/chunker.py` dosyası alındı. `src/utils/cleaning.py` zaten aynı sürümdeydi. İki dosya da orijinal halleriyle kullanılıyor. Eğitim için kullanılan veri yükleyici ve K5'in `app/` klasörü bu güncellemede değiştirilmedi.
