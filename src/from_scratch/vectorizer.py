"""
Cumle ozellik vektoru (feature engineering) — BPE token ID'leri uzerinden. Yalnizca numpy + stdlib.

Ozellikler (cumle basina 6):
  0 position       : habere gore konum, basa yakinlik (1.0 = ilk cumle, ~0 = son)
  1 length         : cumle token uzunlugu / haberdeki en uzun cumle
  2 tfidf          : cumlenin ortalama TF-IDF skoru (TF haber icinde, IDF egitim kumesinde)
  3 has_number     : sayi / yuzde / ay adi iceriyor mu (0/1)
  4 jaccard_first  : ilk cumleyle ortak token orani (Jaccard)
  5 jaccard_title  : baslikla ortak token orani (Jaccard)
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np

from .tokenizer_bpe import BPETokenizer, SPECIAL_TOKENS, EOW, tr_lower

FEATURE_NAMES = ["position", "length", "tfidf", "has_number", "jaccard_first", "jaccard_title"]
_NUM_RE = re.compile(
    r"\d|%|\byüzde\b|\b(ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık)\b"
)


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class SentenceVectorizer:
    def __init__(self, tokenizer: BPETokenizer) -> None:
        self.tok = tokenizer
        self.idf: Dict[int, float] = {}
        self.default_idf: float = 1.0
        self._skip = {tokenizer.token2id[t] for t in SPECIAL_TOKENS if t in tokenizer.token2id}
        if EOW in tokenizer.token2id:
            self._skip.add(tokenizer.token2id[EOW])

    @property
    def n_features(self) -> int:
        return len(FEATURE_NAMES)

    def _content_ids(self, sentence: str) -> List[int]:
        return [i for i in self.tok.encode(sentence) if i not in self._skip]

    def fit(self, docs: Sequence[Sequence[str]]) -> "SentenceVectorizer":
        """docs: her haber icin cumle listesi. IDF cumle duzeyinde hesaplanir."""
        df: Counter = Counter()
        n = 0
        for sents in docs:
            for s in sents:
                df.update(set(self._content_ids(s)))
                n += 1
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.default_idf = math.log(n + 1) + 1.0
        return self

    def transform(self, sentences: Sequence[str], title: str = "") -> np.ndarray:
        n = len(sentences)
        ids = [self._content_ids(s) for s in sentences]
        total = sum(len(x) for x in ids) or 1
        tf = Counter(t for x in ids for t in x)
        max_len = max((len(x) for x in ids), default=1) or 1
        first = set(ids[0]) if n else set()
        title_set = set(self._content_ids(title)) if title else set()

        X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
        for i, (s, x) in enumerate(zip(sentences, ids)):
            X[i, 0] = 1.0 - i / max(n, 1)
            X[i, 1] = len(x) / max_len
            if x:
                X[i, 2] = float(np.mean([(tf[t] / total) * self.idf.get(t, self.default_idf) for t in x]))
            X[i, 3] = 1.0 if _NUM_RE.search(tr_lower(s)) else 0.0
            X[i, 4] = _jaccard(set(x), first)
            X[i, 5] = _jaccard(set(x), title_set)
        return X

    # ---- kaydet / yukle (IDF tablosu)
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"features": FEATURE_NAMES, "default_idf": self.default_idf,
                       "idf": {str(k): v for k, v in self.idf.items()}}, f)

    @classmethod
    def load(cls, path: str, tokenizer: BPETokenizer) -> "SentenceVectorizer":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        v = cls(tokenizer)
        v.default_idf = d["default_idf"]
        v.idf = {int(k): val for k, val in d["idf"].items()}
        return v
