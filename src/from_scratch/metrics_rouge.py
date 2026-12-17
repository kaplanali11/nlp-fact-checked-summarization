"""
Saf Python ROUGE-1 / ROUGE-2 / ROUGE-L (F1). rouge-score / nltk YOK.
Turkce kucuk harf + Unicode kelime tokenizasyonu; govde cikarma (stemming) yok; noktalama sayilmaz.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence

from .tokenizer_bpe import tr_lower


def rouge_tokens(text: str) -> List[str]:
    return re.findall(r"[^\W_]+", tr_lower(text), flags=re.UNICODE)


def _f1(match: int, cand_n: int, ref_n: int) -> float:
    if not match or not cand_n or not ref_n:
        return 0.0
    p, r = match / cand_n, match / ref_n
    return 2 * p * r / (p + r)


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)) if len(tokens) >= n else Counter()


def rouge_n(cand: Sequence[str], ref: Sequence[str], n: int) -> float:
    c, r = _ngrams(cand, n), _ngrams(ref, n)
    return _f1(sum((c & r).values()), sum(c.values()), sum(r.values()))


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Dinamik programlama ile en uzun ortak altdizi uzunlugu (O(len(a)*len(b)), O(len(b)) bellek)."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(cur[-1], prev[j]))
        prev = cur
    return prev[-1]


def rouge_l(cand: Sequence[str], ref: Sequence[str]) -> float:
    return _f1(lcs_length(cand, ref), len(cand), len(ref))


def rouge_scores(candidate: str, reference: str) -> Dict[str, float]:
    c, r = rouge_tokens(candidate), rouge_tokens(reference)
    return {"rouge1": rouge_n(c, r, 1), "rouge2": rouge_n(c, r, 2), "rougeL": rouge_l(c, r)}


def corpus_rouge(candidates: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
    """Ornek bazli F1'in makro ortalamasi (0-1 olcegi)."""
    if len(candidates) != len(references):
        raise ValueError("candidates ve references ayni uzunlukta olmali")
    tot = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for c, r in zip(candidates, references):
        for k, v in rouge_scores(c, r).items():
            tot[k] += v
    n = max(len(candidates), 1)
    return {k: v / n for k, v in tot.items()}
