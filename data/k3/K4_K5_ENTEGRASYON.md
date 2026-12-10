# K3 (mT5-small + LoRA) Teslimat Paketi — K4 & K5 Entegrasyon Notu

## 1. Pakette Neler Var?
- `k3_lora_adapter/`: 100.000 temiz TR-News örneğiyle (1024 giriş / 128 hedef token) eğitilmiş LoRA ağırlıkları (~5.5 MB).
- `val_k4_calibration_100.jsonl` / `.csv`: K4'ün `GuardrailConfig` (entailment/contradiction eşikleri) kalibrasyonu için 100 doğrulama örneği (`clean_text`, `clean_summary`, `lora_orta`, `lora_uzun`).
- `test_k3_outputs_200.jsonl` / `.csv`: 200 test örneği üzerinde Zero-Shot vs LoRA (`kisa`, `orta`, `uzun` modlarında) üretilmiş özetler. K4 NLI sadakat (faithfulness) kıyaslaması ve K2 ROUGE/BLEU tabloları için doğrudan kullanılabilir (tekrar GPU'da özet üretmeye gerek yoktur).
- `stress_tests_k3.json`: DEÜ Duyurusu, Uzay Haberi ve Merkez Bankası metinlerinin tüm uzunluk modlarındaki çıktıları.

## 2. K4 (`src/guardrail`) ve K5 (`app/app.py`) Koddan Nasıl Çağırır?
`k3_lora_adapter` klasörünü proje kökündeki `models/k3_lora_adapter` altına koyarsanız `TurkishT5Summarizer()` otomatik bulur (veya `adapter_path` parametresiyle yolu verebilirsiniz):

```python
from src.summarization.inference import TurkishT5Summarizer
from src.guardrail import GuardrailVerifier, summarize_and_verify

summarizer = TurkishT5Summarizer(adapter_path="models/k3_lora_adapter")
verifier = GuardrailVerifier()

# Doğrudan özetleme (length_mode: "kisa" | "orta" | "uzun")
ozet = summarizer.summarize(metin, length_mode="orta")

# K3 + K4 tek çağrı (K5 Streamlit arayüzü için)
sonuc = summarize_and_verify(summarizer, metin, verifier=verifier, length_mode="orta")
print(sonuc.summary, sonuc.report.faithfulness_score)
```

## 3. Modeli Çalıştırmadan Doğrudan Çıktıları Denetlemek (K4 Hızlı Değerlendirme)
```python
import pandas as pd
from src.guardrail import GuardrailVerifier

df = pd.read_json("test_k3_outputs_200.jsonl", lines=True)
verifier = GuardrailVerifier()

before_scores = [verifier.verify(r.clean_text, r.zero_shot_uzun).faithfulness_score for _, r in df.iterrows()]
after_scores  = [verifier.verify(r.clean_text, r.lora_uzun).faithfulness_score for _, r in df.iterrows()]
print("Zero-Shot Sadakat:", sum(before_scores)/len(before_scores))
print("LoRA Sadakat     :", sum(after_scores)/len(after_scores))
```
