"""
Sifirdan (BPE + ozellik muhendisligi + NumPy MLP) cikarimsal ozetleme egitimi. Yalnizca numpy + stdlib.

Kullanim (proje kokunden):
    python -m src.from_scratch.train_from_scratch                                  # data/custom/my_labeled_news.jsonl
    python -m src.from_scratch.train_from_scratch --cv 5                           # 5-katli capraz dogrulama raporu da ekle
    python -m src.from_scratch.train_from_scratch --augment-k1-csv data/train_clean.csv --augment-rows 20000
    python -m src.from_scratch.train_from_scratch --k1-csv data/train_clean.csv --max-rows 20000   # yalniz K1 verisi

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


def load_k1_csv(
    path: str,
    max_rows: Optional[int] = None,
    max_sentences: int = 30,
    label_k: int = 2,
    min_overlap: float = 0.35,
) -> List[dict]:
    """K1'in train_clean.csv dosyasindan yalnizca referans ozetle yuksek ortusen (kaliteli) haberleri secer."""
    csv.field_size_limit(10 ** 9)
    docs = []
    skipped_low = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            summary = row["clean_summary"].strip()
            sents = split_sentences(row["clean_text"])[:max_sentences]
            if len(sents) < 3 or not summary:
                continue
            scored = [(rouge_scores(s, summary)["rouge1"], i) for i, s in enumerate(sents)]
            scored.sort(reverse=True)
            if not scored or scored[0][0] < min_overlap:
                skipped_low += 1
                continue
            top = {i for sc, i in scored[:label_k] if sc > 0}
            labels = [1 if i in top else 0 for i in range(len(sents))]
            docs.append({"url": f"k1:{len(docs)}", "title": "", "sentences": sents, "labels": labels, "summary": summary})
            if max_rows and len(docs) >= max_rows:
                break
    print(f"[K1 Veri Filtresi] Kabul edilen kaliteli haber: {len(docs)} | Dusuk ortusme nedeniyle elenen: {skipped_low}")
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


# ----------------------------------------------------------------------------- egitim cekirdegi
def fit_pipeline(train: List[dict], val: List[dict], vocab_size: int, min_freq: int, hidden: int, epochs: int,
                 lr: float, l2: float, batch_size: int, seed: int, patience: int, verbose: bool):
    """BPE (yalniz train) -> IDF (yalniz train) -> MLP. (tok, vec, model, history) doner."""
    tok = BPETokenizer().train((s for d in train for s in [d["title"], *d["sentences"]]),
                               vocab_size=vocab_size, min_freq=min_freq)
    vec = SentenceVectorizer(tok).fit([d["sentences"] for d in train])
    Xtr, ytr, _ = build_xy(vec, train)
    Xva, yva, _ = build_xy(vec, val)
    model = MLP(vec.n_features, hidden, lr=lr, l2=l2, seed=seed)
    history = model.fit(Xtr, ytr, Xva, yva, epochs=epochs, batch_size=batch_size, patience=patience,
                        verbose=verbose, log_every=max(1, epochs // 20))
    return tok, vec, model, history, (Xtr, ytr)


def cross_validate(docs: List[dict], folds: int, aug: List[dict], top_k: int, seed: int, **hp) -> dict:
    """K-katli CV: kucuk veride tek bir test bolmesinin gurultusunu azaltir. Augment verisi yalniz egitimde."""
    docs = docs[:]
    random.Random(seed).shuffle(docs)
    chunks = [docs[i::folds] for i in range(folds)]
    rows = []
    for f in range(folds):
        test = chunks[f]
        rest = [d for j, c in enumerate(chunks) if j != f for d in c]
        n_val = max(1, len(rest) // 9)
        val, train = rest[:n_val], rest[n_val:] + aug
        tok, vec, model, _, _ = fit_pipeline(train, val, seed=seed, verbose=False, **hp)
        m = evaluate_docs(model, vec, test, top_k)
        rows.append({"f1": m["classification"]["f1"], **{f"mlp_{k}": v for k, v in m["rouge_mlp"].items()},
                     **{f"lead_{k}": v for k, v in m[f"rouge_lead{top_k}"].items()}})
        print(f"  CV kat {f + 1}/{folds}: cumle F1={rows[-1]['f1']:.3f} | ROUGE-1 MLP={100*rows[-1]['mlp_rouge1']:.2f} "
              f"Lead-{top_k}={100*rows[-1]['lead_rouge1']:.2f}")
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))} for k in rows[0]}
    print(f"\n[CV {folds}-kat, ort±std] ROUGE-1/2/L (x100)")
    for name in ("mlp", "lead"):
        print("  " + ("MLP    " if name == "mlp" else f"Lead-{top_k} ") + " : " + " | ".join(
            f"{100*summary[f'{name}_{m}']['mean']:.2f}±{100*summary[f'{name}_{m}']['std']:.2f}"
            for m in ("rouge1", "rouge2", "rougeL")))
    return {"folds": folds, "summary": summary, "per_fold": rows}


def run_training(docs: List[dict], out_dir: str, gold_docs: Optional[List[dict]] = None, aug_docs: Optional[List[dict]] = None,
                 cv_folds: int = 0, vocab_size: int = 2000, min_freq: int = 2, hidden: int = 32, epochs: int = 150,
                 lr: float = 0.03, l2: float = 1e-3, batch_size: int = 64, patience: int = 20, top_k: int = 2,
                 seed: int = 42, verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    docs = [d for d in docs if usable(d)]
    aug = [d for d in (aug_docs or []) if usable(d)]
    if len(docs) < 10:
        raise SystemExit(f"Yeterli etiketli haber yok ({len(docs)}). En az ~10 gerekir (onerilen 150+). "
                         "Once label_with_ai.py calistir.")
    hp = dict(vocab_size=vocab_size, min_freq=min_freq, hidden=hidden, epochs=epochs, lr=lr, l2=l2,
              batch_size=batch_size, patience=patience)
    metrics: dict = {"hparams": {**hp, "top_k": top_k, "seed": seed, "n_features": len(FEATURE_NAMES)}}

    if cv_folds >= 2:
        print(f"== {cv_folds}-katli capraz dogrulama ({len(docs)} kendi haber" + (f" + {len(aug)} K1 augment" if aug else "") + ") ==")
        metrics["cv"] = cross_validate(docs, cv_folds, aug, top_k, seed, **hp)
        print()

    train, val, test = split_docs(docs, seed)
    train = train + aug
    print(f"Haber sayisi: egitim={len(train)}" + (f" (icinde {len(aug)} K1 augment)" if aug else "")
          + f" dogrulama={len(val)} test={len(test)}" + (f" gold={len(gold_docs)}" if gold_docs else ""))

    tok, vec, model, history, (Xtr, ytr) = fit_pipeline(train, val, seed=seed, verbose=verbose, **hp)
    tok.save(os.path.join(out_dir, "vocab.json"))
    vec.save(os.path.join(out_dir, "idf.json"))
    model.save(os.path.join(out_dir, "model_mlp.npz"))
    print(f"BPE: kelime hazinesi={tok.vocab_size}, birlestirme={len(tok.merges)} | egitim cumle={len(ytr)} "
          f"(pozitif oran={ytr.mean():.2f}) | ozellik={len(FEATURE_NAMES)}")

    metrics.update({"sizes": {"train": len(train), "val": len(val), "test": len(test)}, "history": history,
                    "test": evaluate_docs(model, vec, test, top_k)})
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
    ap.add_argument("--k1-csv", default=None, help="yalniz K1 verisiyle egit (clean_text, clean_summary; otomatik etiket)")
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--augment-k1-csv", default=None, help="kendi veriye ek olarak K1 haberlerini SADECE egitime kat")
    ap.add_argument("--augment-rows", type=int, default=20000)
    ap.add_argument("--cv", type=int, default=0, help="K-katli capraz dogrulama (onerilen 5; kucuk veride guvenilir olcum)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--vocab-size", type=int, default=2000)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20, help="erken durdurma (0 = kapali)")
    ap.add_argument("--lr", type=float, default=0.03)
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
    aug = load_k1_csv(a.augment_k1_csv, a.augment_rows) if a.augment_k1_csv else None
    return run_training(docs, a.out_dir, gold, aug, a.cv, a.vocab_size, a.min_freq, a.hidden, a.epochs, a.lr, a.l2,
                        a.batch_size, a.patience, a.top_k, a.seed)


if __name__ == "__main__":
    main()
