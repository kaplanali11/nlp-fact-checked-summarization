# Hafta 12 deney betikleri (K4)

Rapor: `reports/hafta12_stres_kural_nli.md`. Betikler çalışma ortamındaki mutlak yollarla
(`/home/claude/...`) yazıldı. Yeniden çalıştırmak için yolları repo içindeki karşılıklarına çevir:

| Betik | Ne yapar |
|---|---|
| `exp_decode.py` | K3 üretim ayarı deneyi (Colab GPU). B stres setinin kaynağı |
| `eval_retrieval_gold.py` | Altın kanıta göre retriever kalitesi (Ek A) |
| `exp_cv.py` | Retriever başına eşik CV + oracle kanıt deneyi |
| `data.py`, `nli.py`, `feats.py` | A/B setlerinin yüklenmesi, NLI skorlarının disk önbelleği |
| `rules.py`, `evaluate.py` | Kural varyantları ve değerlendirme (Bölüm 2) |
| `compare.py`, `ens.py` | NLI modeli karşılaştırması ve topluluk (Bölüm 3) |
| `combiner.py` | Lojistik birleştirici denemesi |
| `retr_B.py`, `retr_B2.py` | B setinde retriever karşılaştırması (Bölüm 4) |
| `eval_retrieval_gold_B.py` | B setinde altın kanıta göre retriever kalitesi (Bölüm 4b) |
| `hyb_end2end.py` | lexical ve e5 hibrit, uçtan uca (bge-m3), Bölüm 4c |
