"""Hafta 8 (K4): NLI modelinin [Kaynak Cümle, Özet Cümlesi] çiftlerinde doğruluk/güven testi.

    python -m src.guardrail.eval_nli [--xnli 500] [--out reports/nli_pairs]

1) Elle etiketli çiftler (data/guardrail_eval.json): öncül = gold kanıt cümlesi/cümleleri.
2) (Opsiyonel) XNLI-tr test alt kümesi: modelin genel Türkçe NLI doğruluğu (sağlık kontrolü).
Çıktı: doğruluk, sınıf bazlı P/R/F1, karışıklık matrisi, güven kalibrasyonu (ECE),
entailment eşiği taraması (halüsinasyon tespiti için).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .berturk_nli import FactCheckNLI, LABELS
from .config import GuardrailConfig
from .metrics import accuracy, binary_halluc, calibration, confusion, md_table, per_class


def load_pairs(path: str):
    rows = []
    for d in json.load(open(path, encoding="utf-8")):
        S = d["source_sentences"]
        for c in d["claims"]:
            rows.append({"premise": " ".join(S[i] for i in c["evidence"]), "hyp": c["text"],
                         "gold": c["gold"], "category": c["category"], "doc": d["id"]})
    return rows


def load_xnli(n: int, seed: int = 0):
    from datasets import load_dataset

    ds = load_dataset("facebook/xnli", "tr", split="test")
    names = ds.features["label"].names
    idx = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    return [{"premise": ds[i]["premise"], "hyp": ds[i]["hypothesis"], "gold": names[ds[i]["label"]]} for i in idx]


def evaluate(nli, rows):
    probs = nli.predict_proba([(r["premise"], r["hyp"]) for r in rows])
    pred = [LABELS[max(range(3), key=lambda k: p[k])] for p in probs]
    gold = [r["gold"] for r in rows]
    conf = [max(p) for p in probs]
    cal, ece = calibration(conf, [g == p for g, p in zip(gold, pred)])
    sweep = []
    for t in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        yp = ["entailment" if p[0] >= t else "neutral" for p in probs]
        sweep.append({"threshold": t, **binary_halluc(gold, yp)})
    return {"n": len(rows), "accuracy": accuracy(gold, pred), "per_class": per_class(gold, pred),
            "confusion": confusion(gold, pred), "calibration": cal, "ece": ece,
            "mean_conf_correct": _mean([c for c, g, p in zip(conf, gold, pred) if g == p]),
            "mean_conf_wrong": _mean([c for c, g, p in zip(conf, gold, pred) if g != p]),
            "threshold_sweep": sweep, "pred": pred, "probs": probs}


def _mean(x):
    return sum(x) / len(x) if x else float("nan")


def section(title, res):
    out = [f"## {title} (n={res['n']})", f"**Doğruluk: {res['accuracy']:.3f}** · ECE: {res['ece']:.3f} · "
           f"ort. güven (doğru/yanlış): {res['mean_conf_correct']:.3f} / {res['mean_conf_wrong']:.3f}", ""]
    out.append(md_table(["sınıf", "P", "R", "F1", "destek"],
                        [[k, v["precision"], v["recall"], v["f1"], v["support"]] for k, v in res["per_class"].items()]))
    out += ["", "Karışıklık matrisi (satır=gerçek, sütun=tahmin):", "",
            md_table(["gerçek \\ tahmin", *LABELS], [[t, *[r[p] for p in LABELS]] for t, r in res["confusion"].items()]),
            "", "Güven kalibrasyonu:", "",
            md_table(["aralık", "n", "ort. güven", "doğruluk"],
                     [[r["range"], r["n"], r["mean_conf"], r["accuracy"]] for r in res["calibration"]]),
            "", "Entailment eşiği taraması (pozitif = halüsinasyon):", "",
            md_table(["eşik", "P", "R", "F1", "FP", "FN"],
                     [[s["threshold"], s["precision"], s["recall"], s["f1"], s["fp"], s["fn"]] for s in res["threshold_sweep"]]), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/guardrail_eval.json")
    ap.add_argument("--xnli", type=int, default=0, help="XNLI-tr test'ten rastgele N örnek")
    ap.add_argument("--out", default="reports/nli_pairs")
    a = ap.parse_args()

    cfg = GuardrailConfig()
    nli = FactCheckNLI(cfg.model_name, label_order=cfg.label_order)
    rows = load_pairs(a.data)
    res = evaluate(nli, rows)
    md = [f"# Hafta 8 — NLI çift testi\nModel: `{cfg.model_name}`\n", section("Elle etiketli [kanıt, özet] çiftleri", res)]
    js = {"pairs": {k: v for k, v in res.items() if k not in ("pred", "probs")}}
    wrong = [(r, p) for r, p in zip(rows, res["pred"]) if r["gold"] != p]
    md.append("### Yanlış sınıflananlar\n\n" + md_table(
        ["kategori", "gerçek", "tahmin", "özet cümlesi"], [[r["category"], r["gold"], p, r["hyp"]] for r, p in wrong]) + "\n")
    if a.xnli:
        xr = evaluate(nli, load_xnli(a.xnli))
        md.append(section("XNLI-tr test (genel sağlık kontrolü)", xr))
        js["xnli"] = {k: v for k, v in xr.items() if k not in ("pred", "probs")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text("\n".join(md), encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
