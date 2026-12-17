"""
Egitilmis from-scratch modeli yukleyip herhangi bir Turkce metni ozetler ve cumle onem skorlarini gosterir.

    python -m src.from_scratch.inference_from_scratch                       # ornek metinle demo
    python -m src.from_scratch.inference_from_scratch --file haber.txt --top-k 2
    python -m src.from_scratch.inference_from_scratch --text "..." --title "..."
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List

from .model_mlp import MLP
from .tokenizer_bpe import BPETokenizer, split_sentences
from .vectorizer import SentenceVectorizer

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
DEMO_TEXT = (
    "Merkez Bankası Para Politikası Kurulu, politika faizini 250 baz puan artırarak yüzde 45 seviyesine çıkardığını "
    "açıkladı. Karar metninde, aylık enflasyonun ana eğiliminde belirgin bir düşüş sağlanana kadar parasal sıkılığın "
    "korunacağı vurgulandı. Toplantı sonrasında döviz kurlarında yatay bir seyir izlenirken, borsa endeksi günü yüzde "
    "1,2 yükselişle kapattı. Analistler bir sonraki toplantıda faiz indirimi beklemediklerini söyledi."
)


class FromScratchSummarizer:
    def __init__(self, artifacts_dir: str = DEFAULT_DIR) -> None:
        self.tokenizer = BPETokenizer.load(os.path.join(artifacts_dir, "vocab.json"))
        self.vectorizer = SentenceVectorizer.load(os.path.join(artifacts_dir, "idf.json"), self.tokenizer)
        self.model = MLP.load(os.path.join(artifacts_dir, "model_mlp.npz"))

    def score_sentences(self, text: str, title: str = "") -> Dict[str, object]:
        sents = split_sentences(text)
        if not sents:
            return {"sentences": [], "scores": []}
        scores = self.model.predict_proba(self.vectorizer.transform(sents, title))
        return {"sentences": sents, "scores": [float(s) for s in scores]}

    def summarize_detailed(self, text: str, title: str = "", top_k: int = 2) -> Dict[str, object]:
        out = self.score_sentences(text, title)
        sents, scores = out["sentences"], out["scores"]
        chosen = sorted(sorted(range(len(sents)), key=lambda i: -scores[i])[:top_k])
        return {"summary": " ".join(sents[i] for i in chosen),
                "sentences": [{"index": i, "sentence": s, "score": round(scores[i], 4), "selected": i in chosen}
                              for i, s in enumerate(sents)]}

    def summarize(self, text: str, title: str = "", top_k: int = 2) -> str:
        return self.summarize_detailed(text, title, top_k)["summary"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="From-scratch ozetleyici demo")
    ap.add_argument("--artifacts", default=DEFAULT_DIR)
    ap.add_argument("--text", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--title", default="")
    ap.add_argument("--top-k", type=int, default=2)
    a = ap.parse_args(argv)
    text = a.text or (open(a.file, encoding="utf-8").read() if a.file else DEMO_TEXT)
    res = FromScratchSummarizer(a.artifacts).summarize_detailed(text, a.title, a.top_k)
    print("--- CUMLE ONEM SKORLARI ---")
    for s in res["sentences"]:
        print(f"[{'*' if s['selected'] else ' '}] {s['score']:.3f}  {s['sentence']}")
    print("\n--- OZET ---")
    print(res["summary"])


if __name__ == "__main__":
    main()
