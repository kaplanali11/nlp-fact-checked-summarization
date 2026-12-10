"""Hafta 9 (K1 & K4): anlamsal eşleştirme (retrieval) kalitesi — lexical vs semantic vs hybrid.

    python -m src.guardrail.eval_retrieval [--out reports/retrieval]

Metrik: hit@k = özet cümlesinin gold kanıt cümlesi, seçilen en iyi k pencerenin
birinde yer alıyor mu? (Kanıt kaçarsa NLI doğru cevabı veremez: retrieval üst sınırdır.)
Sadece entailment/contradiction iddiaları sayılır (neutral için kanıt tanımsız).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import md_table
from .retrieval import make_retriever
from .sentence_matcher import window_spans, build_windows


def run(data, kind, size, ks, retr):
    hits = {k: 0 for k in ks}
    tot = 0
    for d in data:
        S = d["source_sentences"]
        spans = window_spans(len(S), size, 1)
        windows = build_windows(S, size, 1)
        claims = [c for c in d["claims"] if c["gold"] != "neutral"]
        if not claims:
            continue
        for k in ks:
            ranked = retr.rank([c["text"] for c in claims], windows, k)
            for c, ids in zip(claims, ranked):
                got = set()
                for j in ids:
                    got.update(range(*spans[j]))
                hits[k] += set(c["evidence"]) <= got
        tot += len(claims)
    return {k: hits[k] / tot for k in ks}, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/guardrail_eval.json")
    ap.add_argument("--out", default="reports/retrieval")
    a = ap.parse_args()
    data = json.load(open(a.data, encoding="utf-8"))
    rows, res = [], {}
    for size, ks in ((1, (1, 2, 3)), (3, (1, 2))):
        for kind in ("lexical", "semantic", "hybrid"):
            r, n = run(data, kind, size, ks, make_retriever(kind))
            res[f"{kind}_w{size}"] = r
            rows.append([kind, size, n, *[r.get(k, "-") for k in (1, 2, 3)]])
    md = ["# Hafta 9 — Retrieval karşılaştırması\n",
          "Tüm kanıt cümleleri seçilen pencerelerde var mı (hit@k)? Kaynak 3-10 cümle; "
          "gerçek haber metinlerinde fark büyür.\n",
          md_table(["yöntem", "pencere", "n", "hit@1", "hit@2", "hit@3"], rows), ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text("\n".join(md), encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
