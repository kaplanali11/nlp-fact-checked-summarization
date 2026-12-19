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

`--check` yerel K3 dosyalarının varlığını ve adaptörün baz model adını denetler. Model yüklemez. İnternet erişimini, K4'ü ve ağırlıkların içeriğini test etmez. Testler için büyük model indirmek gerekmez. İlk gerçek çalıştırmada Hugging Face üzerinden ilgili baz model ve doğrulama modelleri indirilir. Bellek sınırlıysa modelleri tek tek, ayrı süreçlerde çalıştırın.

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

## K1 için uzun metin bağlantısı

Bu dalda K1'in temizleme ve parçalama akışı otomatik çalışmaz. mT5 giriş sınırı özel tokenlar dahil 1024'tür. Sınır aşılırsa o model hata döndürür. K1'in `src/utils/chunker.py` modülü eklendiğinde aşağıdaki bağlantıyı kullanabilirsiniz.

```python
from src.utils.chunker import SentenceChunker
from src.pipeline import run_pipeline

def k1_chunks(text, tokenizer, limit):
    return SentenceChunker(tokenizer, max_tokens=limit, overlap_sentences=0).chunk_text(text)

def summarize_long_article(clean_text):
    return run_pipeline(clean_text, ["v1"], chunker=k1_chunks)
```

Parçalar metin veya `.text` alanı olan nesne olabilir. Aynı parça özetleri tekilleştirilir. Birleştirilen özet, haberin tamamıyla kontrol edilir. Uzunluk hedefi parça başına uygulanır.

## Sürüm kapsamı

Taban `main@30a8f25`. K2 `feature/baseline-rouge@bdb4fcb` birleştirildi. K3 `feature/summarizer-t5@33a4c6c` ve K4 `feat/guardrail@6d2b10b` dallarından çalıştırma için gereken kaynak dosyalar alındı. Eğitim defterleri ve ağırlıklar bu aktarımın dışında. K4'ün kendi `src/guardrail/pipeline.py` dosyası korundu. K1'in `src/utils` dosyaları ve K5'in `app/` klasörü ana daldaki haliyle duruyor.
