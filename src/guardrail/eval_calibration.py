"""Hafta 11 (K4): guardrail'in K3 çıktılarında uçtan uca değerlendirmesi + Factuality Error Rate.

Etiketli şablonlar (reports/etiketli_k3*.csv, sütun ELLE_ETIKET: sadik/uydurma/boş=belirsiz) K3'ün
ORİJİNAL çıktılarına bağlanır: her özet `clean_summary` -> `GuardrailVerifier.verify(kaynak, özet)` ile
denetlenir; üretilen cümleler etiketli cümlelerle birebir eşleştirilir. Yani ölçülen şey analiz kodu
değil, K5'in çağıracağı gerçek pipeline'dır.

FER (Factuality Error Rate):
  - guardrail'siz: tüm cümleler kullanıcıya "güvenilir" sunulur -> FER = uydurma / tüm cümleler
  - guardrail'li : yalnız yeşil cümleler "güvenilir" sunulur -> FER = yeşildeki uydurma / yeşil cümleler
  - özet düzeyi : en az bir uydurma (guardrail'li: en az bir YAKALANMAMIŞ uydurma) içeren özet oranı

Kullanım:
  python -m src.guardrail.eval_calibration [--model ...] [--threshold 0.2] [--concat 3] [--no-entities]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .config import GuardrailConfig
from .text_utils import clean_summary
from .verifier import GuardrailVerifier

LABEL_COL = "ELLE_ETIKET(sadik/uydurma)"
SETS = [  # (K3 varyantı, K3 veri dosyası, etiketli şablon)
    ("lora_orta", "data/k3/val_k4_calibration_100.jsonl", "reports/etiketli_k3.csv"),
    ("lora_uzun", "data/k3/val_k4_calibration_100.jsonl", "reports/etiketli_k3_uzun.csv"),
    ("zero_shot_uzun", "data/k3/test_k3_outputs_200.jsonl", "reports/etiketli_k3_zs.csv"),
]


def run(verifier: GuardrailVerifier, sets=SETS):
    rows, mismatch, n_summ, t0 = [], 0, 0, time.time()
    for variant, data, labels in sets:
        src = [json.loads(l) for l in open(data, encoding="utf-8")]
        lab = defaultdict(dict)
        for r in csv.DictReader(open(labels, encoding="utf-8-sig")):
            lab[int(r["ornek_idx"])][r["ozet_cumlesi"]] = r[LABEL_COL].strip().lower()
        for idx in sorted(lab):
            rep = verifier.verify(src[idx]["clean_text"], clean_summary(src[idx][variant]))
            n_summ += 1
            for res in rep.results:
                if res.sentence not in lab[idx]:
                    mismatch += 1
                    continue
                rows.append(dict(set=variant, data=data, idx=idx, summ=f"{variant}#{idx}", sentence=res.sentence,
                                 label=lab[idx][res.sentence], flag=res.is_hallucination,
                                 verdict=res.verdict.value, e=res.entailment, c=res.contradiction,
                                 reason=res.reason or "", evidence=res.evidence))
    return rows, mismatch, (time.time() - t0) / max(1, n_summ)


def prf(rows):
    tp = sum(r["flag"] and r["label"] == "uydurma" for r in rows)
    fp = sum(r["flag"] and r["label"] == "sadik" for r in rows)
    fn = sum(not r["flag"] and r["label"] == "uydurma" for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    return p, r_, (2 * p * r_ / (p + r_) if p + r_ else 0.0), tp, fp, fn


def fer(rows):
    rows = [r for r in rows if r["label"] in ("sadik", "uydurma")]
    u = sum(r["label"] == "uydurma" for r in rows)
    green = [r for r in rows if not r["flag"]]
    by = defaultdict(list)
    for r in rows:
        by[r["summ"]].append(r)
    n_s = max(1, len(by))
    return dict(
        n=len(rows), n_summ=len(by),
        fer0=u / max(1, len(rows)),
        fer1=sum(r["label"] == "uydurma" for r in green) / max(1, len(green)),
        sfer0=sum(any(r["label"] == "uydurma" for r in v) for v in by.values()) / n_s,
        sfer1=sum(any(r["label"] == "uydurma" and not r["flag"] for r in v) for v in by.values()) / n_s,
        kept=len(green) / max(1, len(rows)),
        lost=sum(r["label"] == "sadik" and r["flag"] for r in rows) / max(1, len(rows) - u),
    )


def boot_ci(rows, key, b=2000, seed=0):
    by = defaultdict(list)
    for r in rows:
        if r["label"] in ("sadik", "uydurma"):
            by[r["summ"]].append(r)
    ids, rng, vals = list(by), random.Random(seed), []
    for _ in range(b):
        vals.append(fer([r for i in (rng.choice(ids) for _ in ids) for r in by[i]])[key])
    vals.sort()
    return vals[int(0.025 * b)], vals[int(0.975 * b)]


def report(rows, mismatch, sec, cfg) -> str:
    uniq = {}
    for r in rows:
        if r["label"] in ("sadik", "uydurma"):
            uniq[(r["data"], r["idx"], r["sentence"])] = r
    P, R, F1, tp, fp, fn = prf(list(uniq.values()))
    f = fer(rows)
    c0, c1 = boot_ci(rows, "fer0"), boot_ci(rows, "fer1")
    s0, s1 = boot_ci(rows, "sfer0"), boot_ci(rows, "sfer1")
    L = [
        "# K4 Hafta 11: Guardrail değerlendirmesi ve Factuality Error Rate (K3 çıktıları)",
        "",
        f"Model `{cfg.model_name}`, entailment eşiği {cfg.entailment_threshold}, birleşik pencere "
        f"{cfg.concat_top_k}, sayı koruması {cfg.check_numbers}, varlık koruması {cfg.check_entities}, "
        f"retriever {cfg.retriever}, kaynak bölücü {cfg.source_splitter}, pencere üst sınırı "
        f"{cfg.max_window_tokens}. Özet başına ortalama süre: {sec:.2f} s.",
        f"Eşleşmeyen cümle: {mismatch} (0 olmalı: pipeline'ın böldüğü cümleler etiketli cümlelerle birebir aynı).",
        "",
        f"## Halüsinasyon tespiti (benzersiz cümle n={len(uniq)}, uydurma={sum(r['label']=='uydurma' for r in uniq.values())})",
        "",
        "| Precision | Recall | F1 | TP | FP | FN |",
        "|---|---|---|---|---|---|",
        f"| {P:.3f} | {R:.3f} | {F1:.3f} | {tp} | {fp} | {fn} |",
        "",
        f"## Factuality Error Rate ({f['n']} gösterilen cümle, {f['n_summ']} özet; %95 GA: özet düzeyinde bootstrap)",
        "",
        "| | Guardrail'siz | Guardrail'li |",
        "|---|---|---|",
        f"| FER (cümle) | {f['fer0']:.1%} [{c0[0]:.1%}, {c0[1]:.1%}] | {f['fer1']:.1%} [{c1[0]:.1%}, {c1[1]:.1%}] |",
        f"| FER (özet: ≥1 uydurma) | {f['sfer0']:.1%} [{s0[0]:.1%}, {s0[1]:.1%}] | {f['sfer1']:.1%} [{s1[0]:.1%}, {s1[1]:.1%}] |",
        f"| Yeşil (güvenilir) gösterilen cümle | 100% | {f['kept']:.1%} |",
        f"| Yanlışlıkla kırmızı yapılan doğru cümle | 0% | {f['lost']:.1%} |",
        "",
        "## Şablon bazında",
        "",
        "| K3 varyantı | cümle | özet | FER yok | FER guardrail | FER özet yok | FER özet guardrail |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, _, _ in SETS:
        g = fer([r for r in rows if r["set"] == name])
        L.append(f"| {name} | {g['n']} | {g['n_summ']} | {g['fer0']:.1%} | {g['fer1']:.1%} | "
                 f"{g['sfer0']:.1%} | {g['sfer1']:.1%} |")
    L += ["", "## Kaçırılan uydurmalar (FN)", ""]
    L += [f"- e={r['e']:.2f} c={r['c']:.2f}: {r['sentence'][:140]}"
          for r in uniq.values() if r["label"] == "uydurma" and not r["flag"]]
    L += ["", "## Yanlış alarmlar (FP)", ""]
    L += [f"- e={r['e']:.2f} {r['reason']}: {r['sentence'][:140]}"
          for r in uniq.values() if r["label"] == "sadik" and r["flag"]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--concat", type=int)
    ap.add_argument("--no-entities", action="store_true")
    ap.add_argument("--retriever", help="lexical | bm25 | semantic | hybrid")
    ap.add_argument("--splitter", help="kaynak cümle bölücü: k1 | k4")
    ap.add_argument("--max-window-tokens", type=int, help="pencere üst sınırı; 0 = kapalı")
    ap.add_argument("--report", default="reports/calibration_eval.md")
    ap.add_argument("--csv", default="reports/calibration_eval_sentences.csv")
    a = ap.parse_args()
    cfg = GuardrailConfig()
    kw = {}
    if a.model:
        kw["model_name"] = a.model
    if a.threshold is not None:
        kw["entailment_threshold"] = a.threshold
    if a.concat is not None:
        kw["concat_top_k"] = a.concat
    if a.no_entities:
        kw["check_entities"] = False
    if a.retriever:
        kw["retriever"] = a.retriever
    if a.splitter:
        kw["source_splitter"] = a.splitter
    if a.max_window_tokens is not None:
        kw["max_window_tokens"] = a.max_window_tokens or None
    cfg = replace(cfg, **kw)
    rows, mismatch, sec = run(GuardrailVerifier(cfg))
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    text = report(rows, mismatch, sec, cfg)
    Path(a.report).write_text(text, encoding="utf-8")
    with open(a.csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
