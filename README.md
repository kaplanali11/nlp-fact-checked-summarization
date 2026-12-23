# Türkçe Metinler İçin Halüsinasyonsuz Otomatik Özetleme ve Çıkarımsal Tutarlılık Denetçisi (Hallu-NLI)

Uzun Türkçe haber metinlerini özetleyen ve üretilen özet cümlelerinin kaynak haberde gerçekten desteklenip desteklenmediğini NLI (Doğal Dil Çıkarımı) ile kontrol eden iki aşamalı hibrit NLP sistemi.

1. **Özetleme Katmanı:** Klasik çıkarımsal `TextRank`, sıfırdan NumPy ile yazılmış `BPE + MLP`, ince ayarlı `mT5-small LoRA (v1)`, `mT5-base FFN LoRA (v2)` ve NLI destekli `mT5-base + Best-of-4`.
2. **Doğrulama (Guardrail) Katmanı:** `intfloat/multilingual-e5-small` + Türkçe BM25 hibrit kanıt araması (`e5_hybrid`), `MoritzLaurer/bge-m3-zeroshot-v2.0` NLI modeli ve sayı / özel isim / eşdeğer ad / Türkçe olumsuzluk kuralları. Desteklenen cümleler arayüzde **yeşil**, kaynak desteği yetersiz görülen cümleler **kırmızı** olarak işaretlenir.

> Ayrıntılı çalışma hattı kullanımı ve geliştirici rehberi için [README_PIPELINE.md](README_PIPELINE.md), ROUGE/BLEU değerlendirme paketi için [README_K2.md](README_K2.md) ve sıfırdan NumPy modeli için [src/from_scratch/README.md](src/from_scratch/README.md) dosyalarına bakabilirsiniz.

---

## Kurulum ve Hızlı Başlangıç

Proje kök dizininde (Python 3.12+ önerilir):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-pipeline.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.pipeline --check
.\.venv\Scripts\python.exe -m src.pipeline --demo --models textrank --no-verify
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Arayüz açıldığında tarayıcıda `http://localhost:8501` adresinden erişilebilir.

### Yerel Model Ağırlıkları (`models/`)

Eğitilmiş model ağırlıkları büyük boyutlu olduğu için Git deposunda tutulmaz (`models/` klasörü `.gitignore` içindedir). `textrank` hiçbir ağırlık dosyası olmadan doğrudan çalışır; diğer modeller için ilgili dosyalar `models/` altına yerleştirilmelidir:

| Model Anahtarı | Yöntem / Taban Model | Gerekli Dosyalar | Hedef Klasör (veya Ortam Değişkeni) |
| --- | --- | --- | --- |
| `textrank` | TF-IDF + PageRank (çıkarımsal) | Gerekmez | — |
| `from_scratch` | Saf NumPy BPE + 6 öznitelikli MLP | `vocab.json`, `idf.json`, `model_mlp.npz` | `models/from_scratch/` (`K3_SCRATCH_DIR`) |
| `v1` | LoRA · `ozcangundes/mt5-small-turkish-summarization` | `adapter_config.json`, `adapter_model.safetensors` | `models/k3_v1_lora_adapter/` (`K3_V1_DIR`) |
| `v2` | FFN LoRA · `csebuetnlp/mT5_multilingual_XLSum` | `adapter_config.json`, `adapter_model.safetensors` | `models/k3_v2_lora_adapter/` (`K3_V2_DIR`) |
| `v2_best4` | V2 ile 4 aday üretimi + K4 NLI seçimi | V2 ile aynı (`verify=True` gerekir) | `models/k3_v2_lora_adapter/` (`K3_V2_DIR`) |

İlk gerçek çalıştırmada taban mT5, E5 ve bge-m3 modelleri Hugging Face üzerinden bir kez (~6–7 GB) indirilir. `v2` ve `v2_best4` için GPU önerilir.

---

## Öne Çıkan Değerlendirme Sonuçları

- **200 TR-News Test Örneği (`results/k2/final_metrics.csv`, 0–100):**
  - `TextRank`: ROUGE-1 `22,32` · ROUGE-2 `12,47` · ROUGE-L `19,97` · BLEU-4 `8,30`
  - `İnce Ayarlı mT5 (LoRA, orta)`: ROUGE-1 **`29,27`** · ROUGE-2 **`17,33`** · ROUGE-L **`26,93`** (`+6,96` puan / `%34,86` artış) · BLEU-4 **`13,60`**
- **Nihai Model Karşılaştırması (`data/k3_v2_jury_benchmark.csv`, n=60):**
  - `mT5-base + Best-of-4 [Canlı Demo]`: ROUGE-1 **`33,77`** · ROUGE-L **`30,38`** · Yeni 3-gram **`%31,7`** · NLI Sadakati **`%90,3`** · Sayı Sadakati **`%96,7`**
- **Doğrulama (Guardrail) Katmanı (`src/guardrail/config.py`):**
  - `bge-m3-zeroshot-v2.0` (`τ=0,40`) + `e5_hybrid` (`α=0,75`, `b=0,15`): Zorlu soyut stres setinde doğru kanıt `hit@1: 0,911 → 0,946`, 460 etiketli cümlede 5-katlı çapraz doğrulama F1 **`0,828`**.
- **Otomatik Testler:** `tests/test_pipeline.py` (34/34), `tests/test_k2.py` (34/34) ve `tests/test_guardrail.py` (38/38) — toplam **106/106 test geçti**.

---

## Proje Klasör Yapısı

```text
├── app/                     # Streamlit canlı web arayüzü (5 sayfa, Altair grafikleri)
├── data/                    # Örnek haberler (samples.json) ve jüri kıyaslama tablosu
├── docs/                    # Hafta 6–12 raporları ve Hafta 13 Final Teknik Proje Raporu (.docx)
├── notebooks/               # Colab eğitim, analiz ve deney defterleri
├── results/k2/              # 200 örneklik ROUGE/BLEU sonuçları ve grafikler
├── src/
│   ├── pipeline.py          # Ortak çalışma hattı (API + CLI JSONL giriş noktası)
│   ├── utils/               # TR-News EDA, temizleme, DataLoader ve cümle parçalama
│   ├── baseline/            # TextRank ve Türkçe ROUGE/BLEU hesaplayıcı
│   ├── summarization/       # mT5 LoRA eğitim, kürasyon ve Best-of-4 çıkarım
│   ├── from_scratch/        # Saf NumPy BPE + MLP özetleme hattı
│   └── guardrail/           # Hibrit kanıt arama (e5_hybrid), NLI ve kural motoru
└── tests/                   # 106 otomatik birim ve entegrasyon testi
```
