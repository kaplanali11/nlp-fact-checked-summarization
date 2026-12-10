"""K3 teslimat paketi üzerinde K4 sadakat (faithfulness) değerlendirmesi — model üretmeden.

    python -m src.guardrail.eval_k3 [--n 200] [--variants zero_shot_uzun lora_uzun lora_orta clean_summary]

Her varyant için: ortalama sadakat skoru (+%95 bootstrap GA), tamamen doğrulanan özet oranı,
kırmızı cümle oranı, sayı-kuralı tetiklenmesi. Kırmızı cümleler elle etiketleme için CSV'ye yazılır.
`clean_summary` = veri setinin referans özeti (kaynağa sadakati de ölçülür: referans da uydurma içerebilir).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

from .config import GuardrailConfig
from .metrics import md_table
from .verifier import GuardrailVerifier


def boot_ci(x, n=2000, seed=0):
    rnd = random.Random(seed)
    means = sorted(sum(rnd.choices(x, k=len(x))) / len(x) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/k3/test_k3_outputs_200.jsonl")
    ap.add_argument("--variants", nargs="+", default=["zero_shot_uzun", "lora_uzun", "lora_orta", "clean_summary"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--retriever", default="lexical")
    ap.add_argument("--out", default="reports/k3_faithfulness")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][: a.n]
    v = GuardrailVerifier(GuardrailConfig(retriever=a.retriever))
    scores = {k: [] for k in a.variants}
    flagged, stats = [], {k: {"sent": 0, "red": 0, "num": 0, "empty": 0} for k in a.variants}
    t0 = time.time()
    for i, r in enumerate(rows):
        for k in a.variants:
            rep = v.verify(r["clean_text"], r[k])
            st = stats[k]
            if rep.is_empty:
                st["empty"] += 1
                continue
            scores[k].append(rep.faithfulness_score)
            st["sent"] += len(rep.results)
            for x in rep.results:
                st["red"] += x.is_hallucination
                st["num"] += bool(x.reason)
                if x.is_hallucination:
                    flagged.append([i, k, x.verdict.value, f"{x.confidence:.3f}", x.reason or "", x.sentence, ""])
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{len(rows)}] {time.time()-t0:.0f}s", file=sys.stderr, flush=True)

    out_rows, js = [], {}
    for k in a.variants:
        s = scores[k]
        lo, hi = boot_ci(s)
        st = stats[k]
        out_rows.append([k, len(s), sum(s) / len(s), f"[{lo:.3f}, {hi:.3f}]", sum(x == 1.0 for x in s) / len(s),
                         st["red"] / max(st["sent"], 1), st["num"], st["empty"]])
        js[k] = {"mean_faithfulness": sum(s) / len(s), "ci95": [lo, hi], "n": len(s), **st}
    md = [f"# K3 çıktıları — K4 sadakat değerlendirmesi (n={len(rows)})\n",
          f"retriever: `{a.retriever}` · eşikler E≥{GuardrailConfig.entailment_threshold}/C≥{GuardrailConfig.contradiction_threshold}\n",
          md_table(["varyant", "n", "ort. sadakat", "%95 GA", "tamamen doğrulanan özet", "kırmızı cümle oranı",
                    "sayı kuralı", "boş"], out_rows), ""]
    if "zero_shot_uzun" in scores and "lora_uzun" in scores and len(scores["zero_shot_uzun"]) == len(scores["lora_uzun"]):
        zs, lo_ = scores["zero_shot_uzun"], scores["lora_uzun"]
        md.append(f"Eşli kıyas (uzun): LoRA daha sadık {sum(b > a_ for a_, b in zip(zs, lo_))}, "
                  f"eşit {sum(b == a_ for a_, b in zip(zs, lo_))}, daha kötü {sum(b < a_ for a_, b in zip(zs, lo_))} örnek.\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text("\n".join(md), encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    with open(a.out + "_flagged_for_labeling.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ornek_idx", "varyant", "k4_karari", "guven", "kural", "ozet_cumlesi", "ELLE_ETIKET(dogru_alarm/yanlis_alarm)"])
        w.writerows(flagged)
    print("\n".join(md))


if __name__ == "__main__":
    main()
