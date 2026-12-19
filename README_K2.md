# K2 — TextRank ve ROUGE/BLEU Değerlendirmesi

Bu paket K2'nin bağımsız görevlerini tamamlar: TextRank baseline, otomatik metrikler, K3'ün zero-shot ve LoRA mT5 çıktılarıyla karşılaştırma ve birim testleri. Ortak `pipeline.py` entegrasyonu K1 ile birlikte yapılacaktır; bu paket mevcut ekip kodunu değiştirmez.

## Veri ve deney ayarları

- K1: `proje.zip` içindeki `proje/data/test_clean.csv` (15.379 örnek).
- K3: `k3_handoff_package.zip` içindeki `test_k3_outputs_200.csv` (200 örnek).
- 200 örneğin tamamı K1 test setinde metin ve referans özet bakımından birebir ve tekil olarak eşleşir.
- TextRank: TF-IDF, kosinüs benzerliği ve ağırlıklı PageRank; en önemli iki cümle orijinal sırasıyla döndürülür. Önceki K2 prototipindeki iki cümle varsayılanı korunmuştur.
- mT5: K3'ün hazır `lora_kisa`, `lora_orta`, `lora_uzun` çıktıları (LoRA ile fine-tune edilmiş mT5). K3 entegrasyon notundaki üç `length_mode` seçeneği değerlendirilir. Model tekrar çalıştırılmamıştır.
- Zero-shot: K3'ün ek LoRA eğitiminden önceki hazır `zero_shot_kisa`, `zero_shot_orta`, `zero_shot_uzun` çıktıları. Bu model tamamen eğitimsiz değildir.
- Yedi değerlendirme koşulu aynı 200 kaynak ve referans üzerinde değerlendirilir. Ana karşılaştırma (TextRank + üç LoRA modu) ayrıca kaydedilir; rapor için yeniden kod değişikliği gerekmez.

## Kurulum ve çalıştırma

Python 3.10+ kullanın. Test edilen ortam Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, NLTK 3.9.2 ve Matplotlib 3.10.8'dir. K2 paketini açın ve `src/` klasörünün bulunduğu dizinde çalıştırın:

```bash
python -m pip install -r requirements-k2.txt
python -m unittest discover -s tests -p test_k2.py -v
python -m src.baseline.compare_models --input ../k3_handoff_package.zip --test-data ../proje.zip
```

ZIP dosyaları başka bir dizindeyse yolları değiştirin. İsterseniz doğrudan `test_k3_outputs_200.csv` ve `test_clean.csv` dosyalarını da verebilirsiniz. ZIP dosyalarını açmanız gerekmez. GPU, PyTorch, model indirme veya NLTK veri indirme gerekmez.

## K1 için fonksiyon imzaları

```python
from src.baseline import summarize_textrank, rouge_scores, bleu_score, corpus_bleu_score

# text: kaynak metin, sentence_count: en fazla seçilecek cümle sayısı
summary = summarize_textrank(text, sentence_count=2)  # -> str

# candidate: üretilen özet, reference: referans özet
scores = rouge_scores(summary, reference)  # -> dict[str, float]
bleu = bleu_score(summary, reference)      # -> float, tek örnek BLEU-4

# Test seti için BLEU: eşit uzunlukta ve aynı sırada iki liste
bleu_all = corpus_bleu_score(candidates, references)  # -> float
```

```text
summarize_textrank(text: str, sentence_count: int = 2) -> str
rouge_scores(candidate: str, reference: str) -> dict[str, float]
bleu_score(candidate: str, reference: str) -> float
corpus_bleu_score(candidates: list[str], references: list[str]) -> float
```

ROUGE anahtarları `ROUGE-1`, `ROUGE-2`, `ROUGE-L`. Tüm fonksiyonların skorları 0–1 aralığındadır. Tek cümle/tek kelime olduğu gibi döner; boş metin boş özet döndürür. Yalnızca stopword içeren veya benzerlik bağlantısı olmayan metinlerde eşit puanlı cümleler kaynak sırasına göre seçilir. Referans özeti olmayan canlı kullanıcı girdilerinde ROUGE/BLEU hesaplanmamalıdır.

## Sonuçlar (0–100 ölçeği)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 |
|---|---:|---:|---:|---:|
| TextRank | 22.32 | 12.47 | 19.97 | 8.30 |
| Fine-tuned mT5 (LoRA, kisa) | 28.41 | 16.80 | 26.40 | 13.58 |
| Fine-tuned mT5 (LoRA, orta) | 29.27 | 17.33 | 26.93 | 13.60 |
| Fine-tuned mT5 (LoRA, uzun) | 27.87 | 16.01 | 25.23 | 11.37 |
| Zero-Shot mT5 (kisa) | 28.15 | 16.30 | 26.08 | 13.28 |
| Zero-Shot mT5 (orta) | 28.96 | 16.95 | 26.59 | 13.43 |
| Zero-Shot mT5 (uzun) | 28.14 | 16.15 | 25.36 | 12.16 |

LoRA orta mod bu 200 örnekte dört metrikte de en yüksek skoru almıştır. LoRA, aynı uzunluktaki zero-shot çıktısına göre kısa ve orta modlarda dört metrikte de daha yüksek; uzun modda dört metrikte de daha düşük skor almıştır. Bu nedenle ek eğitimin her modda iyileşme sağladığı iddia edilmemelidir. TextRank ile orta mod arasındaki ROUGE-L farkı 6,96 puan, göreli artış yaklaşık %34,86’dır. Bu gözlem test setine aittir; mod seçimi için bağımsız doğrulama değildir. ROUGE-1/2/L örnek başına F1 değerlerinin aritmetik ortalamasıdır. BLEU, NLTK ile hesaplanan corpus BLEU-4'tür (eşit ağırlıklar, smoothing yok); tekil BLEU değerlerinin ortalaması değildir. Tüm değerlendirme koşullarında aynı Türkçe küçük harf dönüşümü ve Unicode kelime tokenizasyonu kullanılır. Noktalama işaretleri çıkarılır, stemming yapılmaz.

### Çıktılar (`results/k2/`)

- `final_metrics.csv`: yedi değerlendirme koşulunun toplu skorları (0–1) ve ortalama özet token sayısı.
- `per_sample_metrics.csv`: 1.400 satır (200 örnek × 7 değerlendirme koşulu); örnek bazında ROUGE ve uzunluklar. `sample_id` K3 CSV veri satırı, `k1_data_row` K1 CSV veri satırı (başlık hariç, 1'den başlar).
- `textrank_predictions.csv`: 200 TextRank özeti; manuel inceleme için. Kaynak haberlerden alıntılar içerdiğinden herkese açık repoya yüklemeden önce veri paylaşım iznini kontrol edin.
- `comparison_chart.png`: yedi koşulu içeren tam grafik (0–100).
- `primary_metrics.csv`: yalnızca TextRank ve üç LoRA modunun toplu skorları (0–1).
- `primary_comparison_chart.png`: yalnızca ana karşılaştırma grafiği (0–100).
- `evaluation_metadata.json`: veri eşleşmesi, deney ayarları, dosya SHA-256 değerleri ve ortam sürümleri.
- `test_log.txt`: 34 başarılı birim testinin çıktısı.

## Sınırlamalar

- Sonuçlar K3'ün seçtiği 200 test örneğine aittir, 15.379 örneğin tamamına değil. Örnekleme yöntemi doğrulanmamıştır.
- TextRank iki cümle seçtiğinden ortalama 40,89 kelime tokenı üretir; LoRA kısa 20,09, orta 23,56, uzun 32,06; zero-shot kısa 21,46, orta 23,93, uzun 29,20; referanslar 21,72. Uzunluklar eşit değildir; test sonuçlarına göre ayar optimizasyonu yapılmamıştır.
- Cümle ayrımı basit noktalama kurallarına dayanır; kısaltmalarda hatalar olabilir. Türkçe ekler için stemming kullanılmaz.
- ROUGE/BLEU metinsel örtüşme ölçer; halüsinasyon veya olgusal tutarlılığı tek başına ölçmez. Bu değerlendirme K4'ün NLI testlerinin yerine geçmez.
- K3'ün sağladığı çıktılar kullanılmıştır; eğitim ve inference yeniden doğrulanmamıştır. Ortak pipeline ve arayüz uçtan uca test edilmemiştir.

## Ortak repoya aktarım

`feature/baseline-rouge` dalında mevcut dosyaları inceleyip `src/baseline/` içindeki dört Python dosyasını, `tests/test_k2.py`, `requirements-k2.txt` ve `README_K2.md` dosyalarını ekleyin/güncelleyin. Ortak `requirements.txt` ve `src/__init__.py` dosyalarının üzerine yazmayın. K5 için toplu sonuç CSV'lerini ve grafikleri paylaşın. Ana karşılaştırma ayrı sunulabilir; ek eğitim hakkında yorum yapılırsa zero-shot sonuçlarındaki uzun mod düşüşü de dikkate alınmalıdır. K1/K3 ZIP'lerini, model ağırlıklarını, ham veri ve haber özetlerini izinsiz repoya eklemeyin. K1 ile ortak `pipeline.py` entegrasyonunu ve uçtan uca testi daha sonra gerçekleştirin.
