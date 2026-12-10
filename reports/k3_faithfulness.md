# K3 çıktıları — K4 sadakat değerlendirmesi (n=80)

retriever: `lexical` · eşikler E≥0.6/C≥0.5

| varyant | n | ort. sadakat | %95 GA | tamamen doğrulanan özet | kırmızı cümle oranı | sayı kuralı | boş |
|---|---|---|---|---|---|---|---|
| zero_shot_uzun | 80 | 0.893 | [0.838, 0.941] | 0.812 | 0.099 | 1 | 0 |
| lora_uzun | 80 | 0.919 | [0.863, 0.963] | 0.875 | 0.064 | 0 | 0 |
| clean_summary | 80 | 0.493 | [0.389, 0.598] | 0.412 | 0.487 | 4 | 0 |

Eşli kıyas (uzun): LoRA daha sadık 10, eşit 65, daha kötü 5 örnek.
