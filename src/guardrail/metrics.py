"""Bağımlılıksız sınıflandırma metrikleri (K4 değerlendirme betikleri için)."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

LABELS = ("entailment", "neutral", "contradiction")


def confusion(y_true: Sequence[str], y_pred: Sequence[str], labels=LABELS) -> Dict[str, Dict[str, int]]:
    c = Counter(zip(y_true, y_pred))
    return {t: {p: c[(t, p)] for p in labels} for t in labels}


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def per_class(y_true, y_pred, labels=LABELS) -> Dict[str, Dict[str, float]]:
    out = {}
    for l in labels:
        tp = sum(t == l and p == l for t, p in zip(y_true, y_pred))
        fp = sum(t != l and p == l for t, p in zip(y_true, y_pred))
        fn = sum(t == l and p != l for t, p in zip(y_true, y_pred))
        out[l] = {**prf(tp, fp, fn), "support": sum(t == l for t in y_true)}
    return out


def accuracy(y_true, y_pred) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def binary_halluc(y_true, y_pred) -> Dict[str, float]:
    """Pozitif sınıf = halüsinasyon (entailment DEĞİL). Recall = yakalama oranı."""
    tp = sum(t != "entailment" and p != "entailment" for t, p in zip(y_true, y_pred))
    fp = sum(t == "entailment" and p != "entailment" for t, p in zip(y_true, y_pred))
    fn = sum(t != "entailment" and p == "entailment" for t, p in zip(y_true, y_pred))
    tn = sum(t == "entailment" and p == "entailment" for t, p in zip(y_true, y_pred))
    return {**prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def calibration(conf: Sequence[float], correct: Sequence[bool], bins: int = 5) -> Tuple[List[dict], float]:
    """Güven aralığı başına doğruluk ve ECE (beklenen kalibrasyon hatası)."""
    rows, ece, n = [], 0.0, len(conf)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        avg = sum(conf[i] for i in idx) / len(idx)
        ece += len(idx) / n * abs(acc - avg)
        rows.append({"range": f"{lo:.1f}-{hi:.1f}", "n": len(idx), "mean_conf": avg, "accuracy": acc})
    return rows, ece


def md_table(header: List[str], rows: List[List]) -> str:
    f = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(f(x) for x in r) + " |" for r in rows])
