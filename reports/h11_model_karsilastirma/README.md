# Model karşılaştırmasını yeniden üretmek

1. `notebooks/colab/k4_nli_karsilastirma.ipynb` Colab'da (T4 GPU) çalışır: `score_compact.py` her model için
   `cs_<model>.json` üretir (cümle başına [maxE_pencere, maxC_pencere, E_birlesik, C_birlesik]).
2. Analiz: `K4_BASE=reports/h11_model_karsilastirma K4_SRC=. K4_REPORTS=reports K4_CV=1 python reports/h11_model_karsilastirma/analyze.py cs_*.json`
   - `work.json`: 160 kaynak metin ve özet cümleleri (anahtar `n:j`)
   - `final_labels.json`: `s` sadık, `u:neden` uydurma, `b:neden` belirsiz (hariç)
Sonuç tablosu: `reports/model_comparison.md`. Uçtan uca (gerçek pipeline) ölçüm için: `python -m src.guardrail.eval_calibration`.
