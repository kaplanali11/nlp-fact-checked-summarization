"""Eşik kalibrasyonu (GuardrailConfig.entailment_threshold) — K3'ün val_k4_calibration_100 seti için.

Paketteki 100 örnek ETİKETSİZ (sadece kaynak, referans ve LoRA özetleri var). İki adım:

  1) python -m src.guardrail.calibrate prepare [--variant lora_orta] [--n 100]
       -> reports/calibration_template.csv   (her özet cümlesi + NLI'nın max entailment/contradiction skorları)
       Son sütunu ELLE doldur: "sadik" (kaynakta doğrulanıyor) / "uydurma" (kaynakta yok veya çelişiyor).
  2) python -m src.guardrail.calibrate fit [--labels reports/calibration_template.csv]
       -> reports/calibration_report.md   (eşik taraması: P/R/F1, "uydurma" pozitif sınıf)

Etiketleyici ipucu: cümleyi `kaynak` ile karşılaştır; sadece yeni bilgi/sayı/isim varsa "uydurma".
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .config import GuardrailConfig
from .metrics import md_table, prf
from .sentence_matcher import split_and_match
from .text_utils import clean_summary
from .verifier import GuardrailVerifier

LABEL_COL = "ELLE_ETIKET(sadik/uydurma)"


def prepare(a):
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][: a.n]
    cfg = GuardrailConfig()
    v = GuardrailVerifier(cfg)
    out = []
    for i, r in enumerate(rows):
        m = split_and_match(r["clean_text"], clean_summary(r[a.variant]), cfg.window_sizes,
                            cfg.window_stride, cfg.top_k_windows, retriever=v.retriever,
                            concat_top_k=cfg.concat_top_k)
        pairs = [(w, x["hypothesis"]) for x in m for w in x["premises"]]
        probs = v.backend.predict_proba(pairs)
        k = 0
        for x in m:
            ps = probs[k:k + len(x["premises"])]
            k += len(x["premises"])
            best = max(range(len(ps)), key=lambda j: ps[j][0])
            out.append([i, x["hypothesis"], f"{max(p[0] for p in ps):.4f}", f"{max(p[2] for p in ps):.4f}",
                        x["premises"][best], r["clean_text"][:600], ""])
        print(f"[{i+1}/{len(rows)}]", flush=True)
    Path(a.template).parent.mkdir(parents=True, exist_ok=True)
    with open(a.template, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ornek_idx", "ozet_cumlesi", "max_entailment", "max_contradiction", "en_iyi_kanit_penceresi",
                    "kaynak_ilk_600_karakter", LABEL_COL])
        w.writerows(out)
    print(f"{len(out)} cümle yazıldı -> {a.template}. Son sütunu doldurup `fit` çalıştır.")


def fit(a):
    rows = [r for r in csv.DictReader(open(a.labels, encoding="utf-8-sig")) if r[LABEL_COL].strip()]
    if not rows:
        raise SystemExit("Etiketli satır yok. Son sütunu 'sadik' veya 'uydurma' ile doldur.")
    y = [r[LABEL_COL].strip().lower() == "uydurma" for r in rows]
    e = [float(r["max_entailment"]) for r in rows]
    res, best = [], None
    for t in [x / 100 for x in range(20, 100, 5)] + [0.97, 0.99]:
        pred = [x < t for x in e]  # entailment eşiğin altındaysa "uydurma" işaretle
        tp = sum(p and q for p, q in zip(pred, y)); fp = sum(p and not q for p, q in zip(pred, y))
        fn = sum((not p) and q for p, q in zip(pred, y))
        m = prf(tp, fp, fn)
        res.append([t, m["precision"], m["recall"], m["f1"], tp, fp, fn])
        if best is None or m["f1"] > best[3]:
            best = res[-1]
    md = [f"# Eşik kalibrasyonu (n={len(rows)} etiketli cümle, uydurma={sum(y)})\n",
          md_table(["entailment eşiği", "P", "R", "F1", "TP", "FP", "FN"], res),
          f"\nEn iyi F1: eşik **{best[0]}** (P={best[1]:.3f}, R={best[2]:.3f}, F1={best[3]:.3f}). "
          f"Mevcut varsayılan: {GuardrailConfig.entailment_threshold}.",
          "\nUYARI: uydurma sayısı azsa (<20) eşik tahmini gürültülüdür; çok sayıda sadık/az sayıda uydurma "
          "durumunda F1 yanıltıcıdır, recall'ı da bak."]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--data", default="data/k3/val_k4_calibration_100.jsonl")
    p.add_argument("--variant", default="lora_orta")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--template", default="reports/calibration_template.csv")
    q = sp.add_parser("fit")
    q.add_argument("--labels", default="reports/calibration_template.csv")
    q.add_argument("--report", default="reports/calibration_report.md")
    a = ap.parse_args()
    {"prepare": prepare, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    main()
