"""Hafta 10 (K3 & K4): hata analizi — sistem nerede uydurma bilgiyi kaçırıyor, nerede yanlış alarm veriyor?

    python -m src.guardrail.error_analysis [--retriever lexical|semantic|hybrid] [--no-numeric-guard]
    python -m src.guardrail.error_analysis --k3          # K3'ün gerçek özetlerini de denetle (etiketleme şablonu üretir)

Uçtan uca (retrieval + NLI + sayı koruması) çalışır. Kategori bazında:
  - halüsinasyon kategorileri (gold != entailment): YAKALAMA oranı (recall)
  - sadık kategoriler (gold == entailment): YANLIŞ ALARM oranı
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .config import GuardrailConfig
from .metrics import binary_halluc, md_table
from .verifier import GuardrailVerifier


def run_claims(verifier, data):
    rows = []
    for d in data:
        src = " ".join(d["source_sentences"])
        for c in d["claims"]:
            rep = verifier.verify(src, c["text"])
            r = rep.results[0]
            rows.append({"doc": d["id"], "claim": c["text"], "gold": c["gold"], "category": c["category"],
                         "pred": r.verdict.value, "flagged": r.is_hallucination, "reason": r.reason,
                         "e": r.entailment, "n": r.neutral, "c": r.contradiction, "evidence": r.evidence})
    return rows


def analyze(rows):
    gold_h = [r["gold"] != "entailment" for r in rows]
    y_t = ["neutral" if h else "entailment" for h in gold_h]
    y_p = ["neutral" if r["flagged"] else "entailment" for r in rows]
    bin_ = binary_halluc(y_t, y_p)
    cats = defaultdict(lambda: [0, 0])  # [flagged, total]
    for r in rows:
        cats[r["category"]][0] += r["flagged"]
        cats[r["category"]][1] += 1
    return bin_, cats


def failure_mode(r) -> str:
    if r["gold"] == "entailment" and r["flagged"]:
        return "YANLIŞ ALARM (doğru cümle kırmızı)"
    if r["gold"] != "entailment" and not r["flagged"]:
        return "KAÇIRILAN HALÜSİNASYON (yeşil gösterilecekti)"
    return ""


def k3_section(verifier, data, out_csv):
    from src.summarization.inference import TurkishT5Summarizer

    k3 = TurkishT5Summarizer()
    lines, rows = ["## K3 gerçek özetleri (etiketsiz — elle doğrulanmalı)\n"], []
    for d in data:
        src = " ".join(d["source_sentences"])
        rep = verifier.verify(src, k3.summarize(src))
        lines.append(f"**{d['id']}** — doğrulanan oran: {rep.faithfulness_score:.0%}\n")
        for r in rep.results:
            lines.append(f"- {'🟢' if not r.is_hallucination else '🔴'} `{r.verdict.value}` "
                         f"({r.confidence:.2f}{', ' + r.reason if r.reason else ''}) {r.sentence}")
            rows.append([d["id"], r.sentence, r.verdict.value, f"{r.confidence:.3f}", r.reason or "", ""])
        lines.append("")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["doc", "ozet_cumlesi", "k4_karari", "guven", "kural", "ELLE_ETIKET(entailment/neutral/contradiction)"])
        w.writerows(rows)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/guardrail_eval.json")
    ap.add_argument("--retriever", default="lexical")
    ap.add_argument("--no-numeric-guard", action="store_true")
    ap.add_argument("--k3", action="store_true")
    ap.add_argument("--out", default="reports/error_analysis")
    a = ap.parse_args()

    data = json.load(open(a.data, encoding="utf-8"))
    cfg = GuardrailConfig(retriever=a.retriever, check_numbers=not a.no_numeric_guard)
    v = GuardrailVerifier(cfg)
    rows = run_claims(v, data)
    bin_, cats = analyze(rows)

    md = [f"# Hafta 10 — Hata analizi\nModel: `{cfg.model_name}` · retriever: `{cfg.retriever}` · "
          f"sayı koruması: {'açık' if cfg.check_numbers else 'KAPALI'} · eşikler: E≥{cfg.entailment_threshold}, "
          f"C≥{cfg.contradiction_threshold}\n",
          f"Halüsinasyon tespiti (n={len(rows)}): **Precision {bin_['precision']:.3f} · Recall {bin_['recall']:.3f} · "
          f"F1 {bin_['f1']:.3f}** (TP={bin_['tp']}, FP={bin_['fp']}, FN={bin_['fn']}, TN={bin_['tn']})\n",
          "## Kategori bazında", ""]
    crow = []
    for cat, (fl, tot) in sorted(cats.items()):
        faithful = cat in ("paraphrase", "multi_sentence")
        crow.append([cat, "sadık" if faithful else "halüsinasyon", tot,
                     f"{fl}/{tot} kırmızı" + ((" (yanlış alarm)" if fl else "") if faithful
                                            else (" (hepsi yakalandı)" if fl == tot else f" ({tot - fl} kaçırıldı)"))])
    md += [md_table(["kategori", "gerçek tür", "n", "sistem"], crow), "", "## Hatalı kararlar", ""]
    bad = [r for r in rows if failure_mode(r)]
    md.append(md_table(["tür", "kategori", "gold", "tahmin", "E/N/C", "cümle"],
                       [[failure_mode(r), r["category"], r["gold"], r["pred"],
                         f"{r['e']:.2f}/{r['n']:.2f}/{r['c']:.2f}", r["claim"]] for r in bad]) if bad else "Hata yok.")
    md.append("\n### Kaçırılanların kanıt penceresi\n")
    for r in bad:
        if r["gold"] != "entailment":
            md.append(f"- *{r['claim']}* ← NLI'nın baktığı kanıt: “{r['evidence']}”")
    if a.k3:
        md += ["", k3_section(v, data, a.out + "_k3_label_template.csv")]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text("\n".join(md), encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps({"binary": bin_, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
