# from_scratch — Sıfırdan Türkçe Haber Özetleme Hattı

Hazır model kullanmadan: kendi toplanan/etiketlenen veri + kendi yazılmış BPE tokenizer + NumPy MLP + ROUGE.
Model/tokenizer/vektörleştirme/metrik kodlarında yalnızca **standart Python + numpy** kullanılır
(`torch`, `transformers`, `sklearn`, `nltk`, `rouge-score` yok). Mevcut mT5+LoRA (`src/summarization/`) ve NLI (`src/guardrail/`) koduna dokunmaz.

Yaklaşım: **çıkarımsal (extractive)** — her cümle için önem skoru tahmin edilir, en yüksek `top_k` cümle özet olur.

## Çalıştırma sırası (proje kökünden)
```bash
pip install numpy feedparser trafilatura           # feedparser/trafilatura yalnızca veri toplamada
python -m src.from_scratch.smoke_test              # 0) API'siz/internetsiz doğrulama
python -m src.from_scratch.data_pipeline.collect_news --max-per-feed 40       # 1) data/custom/raw_news.csv
copy src\from_scratch\.env.example .env            #    .env'i AC, GEMINI_API_KEY= satirina anahtarini yaz (bos kalirsa 403 alirsin)
python -m src.from_scratch.data_pipeline.label_with_ai --limit 300 --gold-size 40   # 2) my_labeled_news.jsonl + gold_test.jsonl (kesilirse ayni komutla devam eder)
# gold_test.jsonl'i elle kontrol et, "verified": true yap
python -m src.from_scratch.train_from_scratch --cv 5   # 3) eğitim + 5-katlı CV + Lead-2 karşılaştırması
python -m src.from_scratch.inference_from_scratch --file haber.txt                  # 4) demo (haber.txt'yi kendin olustur)
```
Colab'da eğitim: `notebooks/07_from_scratch_colab.ipynb` (veri/çıktı Drive'da kalır).
K1 verisini eğitime eklemek için: `--augment-k1-csv data/train_clean.csv --augment-rows 20000` (yalnız eğitime girer, test kendi verindir).

## Dosyalar
| Dosya | İş |
|---|---|
| `tokenizer_bpe.py` | Türkçe küçük harf (İ→i, I→ı), cümle/kelime ayırma, sıfırdan BPE |
| `vectorizer.py` | 6 özellik: konum, uzunluk, ort. TF-IDF, sayı/tarih/yüzde, ilk cümle ve başlık Jaccard |
| `model_mlp.py` | NumPy MLP (ReLU→Sigmoid), He init, ağırlıklı BCE+L2, manuel backprop, momentumlu mini-batch SGD |
| `metrics_rouge.py` | ROUGE-1/2/L (LCS ile) |
| `train_from_scratch.py` / `inference_from_scratch.py` | Uçtan uca eğitim / demo |
| `data_pipeline/` | RSS toplama + LLM etiketleme (`call_llm` tek değişim noktası) |

Not: `gold_test.jsonl` elle doğrulanacak ayrı test setidir (`"verified": true` yap); eğitimden hariç tutulur.
