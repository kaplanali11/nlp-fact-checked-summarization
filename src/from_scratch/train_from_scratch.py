"""
Sifirdan (BPE + ozellik muhendisligi + NumPy MLP) cikarimsal ozetleme egitimi. Yalnizca numpy + stdlib.

Kullanim (proje kokunden):
    python -m src.from_scratch.train_from_scratch                                  # data/custom/my_labeled_news.jsonl
    python -m src.from_scratch.train_from_scratch --k1-csv data/train_clean.csv --max-rows 20000
    python -m src.from_scratch.train_from_scratch --epochs 80 --hidden 32 --vocab-size 6000

Cikti (src/from_scratch/artifacts/): vocab.json, idf.json, model_mlp.npz, metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from typing import Dict, List, Optional, Sequence

import numpy as np

from .metrics_rouge import corpus_rouge, rouge_scores, rouge_tokens
from .model_mlp import MLP, binary_prf
from .tokenizer_bpe import BPETokenizer, split_sentences
from .vectorizer import FEATURE_NAMES, SentenceVectorizer

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


# ----------------------------------------------------------------------------- veri
def auto_label(sentences: Sequence[str], summary: str, k: int = 2) -> List[int]:
    """Gercek ozetle ROUGE-1 F1'i en yuksek k cumleyi 1, digerlerini 0 etiketler (K1 verisi icin)."""
    ref = rouge_tokens(summary)
    scored = [(rouge_scores(s, summary)["rouge1"] if ref else 0.0, i) for i, s in enumerate(sentences)]
    top = {i for sc, i in sorted(scored, reverse=True)[:k] if sc > 0}
    return [1 if i in top else 0 for i in range(len(sentences))]


def load_jsonl_docs(path: str) -> List[dict]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                docs.append({"url": d.get("url", ""), "title": d.get("title", ""), "sentences": d["sentences"],
                             "labels": d["labels"], "summary": d.get("summary", "")})
    return docs


def load_k1_csv(path: str, max_rows: Optional[int] = None, max_sentences: int = 30, label_k: int = 2) -> List[dict]:
    csv.field_size_limit(10 ** 9)
    docs = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sents = split_sentences(row["clean_text"])[:max_sentences]
            if len(sents) < 3 or not row["clean_summary"].strip():
                continue
            docs.append({"url": f"k1:{len(docs)}", "title": "", "sentences": sents,
                         "labels": auto_label(sents, row["clean_summary"], label_k), "summary": row["clean_summary"]})
            if max_rows and len(docs) >= max_rows:
                break
    return docs


def usable(d: dict) -> bool:
    return len(d["sentences"]) >= 2 and len(d["sentences"]) == len(d["labels"]) and sum(d["labels"]) >= 1


def split_docs(docs: List[dict], seed: int, val_frac: float = 0.1, test_frac: float = 0.1):
    docs = docs[:]
    random.Random(seed).shuffle(docs)
    n = len(docs)
    n_test, n_val = max(1, int(n * test_frac)), max(1, int(n * val_frac))
    return docs[n_test + n_val:], docs[n_test:n_test + n_val], docs[:n_test]


def build_xy(vec: SentenceVectorizer, docs: Sequence[dict]):
    Xs, ys, offsets = [], [], [0]
    for d in docs:
        Xs.append(vec.transform(d["sentences"], d["title"]))
        ys.append(np.array(d["labels"], dtype=np.float64))
        offsets.append(offsets[-1] + len(d["sentences"]))
    return np.vstack(Xs), np.concatenate(ys), offsets


def pick_summary(sentences: Sequence[str], scores: np.ndarray, top_k: int) -> str:
    idx = sorted(np.argsort(-scores)[:top_k].tolist())     # en yuksek top_k cumle, haber sirasinda
    return " ".join(sentences[i] for i in idx)


def evaluate_docs(model: MLP, vec: SentenceVectorizer, docs: Sequence[dict], top_k: int) -> Dict[str, dict]:
    X, y, off = build_xy(vec, docs)
    probs = model.predict_proba(X)
    mlp_sum, lead_sum, refs = [], [], []
    for i, d in enumerate(docs):
        s = probs[off[i]:off[i + 1]]
        mlp_sum.append(pick_summary(d["sentences"], s, top_k))
        lead_sum.append(" ".join(d["sentences"][:top_k]))
        refs.append(d["summary"])
    return {"classification": binary_prf(y, probs), "n_docs": len(docs), "n_sentences": int(len(y)),
            "rouge_mlp": corpus_rouge(mlp_sum, refs), f"rouge_lead{top_k}": corpus_rouge(lead_sum, refs)}


# ----------------------------------------------------------------------------- ana akis
def run_training(docs: List[dict], out_dir: str, gold_docs: Optional[List[dict]] = None, vocab_size: int = 4000,
                 min_freq: int = 2, hidden: int = 16, epochs: int = 60, lr: float = 0.05, l2: float = 1e-3,
                 batch_size: int = 64, top_k: int = 2, seed: int = 42, verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    docs = [d for d in docs if usable(d)]
    if len(docs) < 10:
        raise SystemExit(f"Yeterli etiketli haber yok ({len(docs)}). En az ~10 gerekir (onerilen 300+).")
    train, val, test = split_docs(docs, seed)
    print(f"Haber sayisi: egitim={len(train)} dogrulama={len(val)} test={len(test)}"
          + (f" gold={len(gold_docs)}" if gold_docs else ""))

    # 1) BPE: YALNIZCA egitim setiyle
    tok = BPETokenizer().train((s for d in train for s in [d["title"], *d["sentences"]]),
                               vocab_size=vocab_size, min_freq=min_freq)
    tok.save(os.path.join(out_dir, "vocab.json"))
    print(f"BPE: kelime hazinesi={tok.vocab_size}, birlestirme={len(tok.merges)}")

    # 2) Ozellikler (IDF yalniz egitimden)
    vec = SentenceVectorizer(tok).fit([d["sentences"] for d in train])
    vec.save(os.path.join(out_dir, "idf.json"))
    Xtr, ytr, _ = build_xy(vec, train)
    Xva, yva, _ = build_xy(vec, val)
    print(f"Ozellikler {FEATURE_NAMES} | egitim cumle={len(ytr)} (pozitif oran={ytr.mean():.2f})")

    # 3) MLP
    model = MLP(vec.n_features, hidden, lr=lr, l2=l2, seed=seed)
    history = model.fit(Xtr, ytr, Xva, yva, epochs=epochs, batch_size=batch_size, verbose=verbose,
                        log_every=max(1, epochs // 20))
    model.save(os.path.join(out_dir, "model_mlp.npz"))

    # 4) Degerlendirme
    metrics = {"hparams": {"vocab_size": tok.vocab_size, "hidden": hidden, "epochs": epochs, "lr": lr, "l2": l2,
                           "batch_size": batch_size, "top_k": top_k, "seed": seed},
               "sizes": {"train": len(train), "val": len(val), "test": len(test)},
               "history": history, "test": evaluate_docs(model, vec, test, top_k)}
    if gold_docs:
        metrics["gold"] = evaluate_docs(model, vec, [d for d in gold_docs if usable(d)], top_k)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    for name in ("test", "gold"):
        if name in metrics:
            m = metrics[name]
            c, r, l = m["classification"], m["rouge_mlp"], m[f"rouge_lead{top_k}"]
            print(f"\n[{name.upper()}] n={m['n_docs']} | cumle P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f}")
            print(f"  MLP     : ROUGE-1={100*r['rouge1']:.2f} ROUGE-2={100*r['rouge2']:.2f} ROUGE-L={100*r['rougeL']:.2f}")
            print(f"  Lead-{top_k}  : ROUGE-1={100*l['rouge1']:.2f} ROUGE-2={100*l['rouge2']:.2f} ROUGE-L={100*l['rougeL']:.2f}")
    print(f"\nArtefaktlar: {out_dir}")
    return metrics


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="From-scratch cikarimsal ozetleme egitimi (BPE + NumPy MLP)")
    ap.add_argument("--data", default="data/custom/my_labeled_news.jsonl")
    ap.add_argument("--gold", default="data/custom/gold_test.jsonl", help="elle dogrulanan ayri test seti (varsa)")
    ap.add_argument("--k1-csv", default=None, help="K1'in train_clean.csv'si (clean_text, clean_summary); otomatik etiketler")
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--vocab-size", type=int, default=4000)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    docs = load_k1_csv(a.k1_csv, a.max_rows) if a.k1_csv else load_jsonl_docs(a.data)
    gold = load_jsonl_docs(a.gold) if a.gold and os.path.exists(a.gold) else None
    if gold:   # gold haberleri egitim/dogrulama/testten cikar (sizinti olmasin)
        gold_urls = {g["url"] for g in gold}
        docs = [d for d in docs if d["url"] not in gold_urls]
    return run_training(docs, a.out_dir, gold, a.vocab_size, a.min_freq, a.hidden, a.epochs, a.lr, a.l2,
                        a.batch_size, a.top_k, a.seed)


if __name__ == "__main__":
    main()
