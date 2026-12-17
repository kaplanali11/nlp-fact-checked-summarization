"""
Cumle ozellik vektoru (feature engineering) — BPE token ID'leri uzerinden. Yalnizca numpy + stdlib.

16 ozellik / cumle:
  position, inv_rank, is_first        : habere gore konum (basa yakinlik, 1/(sira+1), ilk cumle bayragi)
  length_rel, length_abs              : haberdeki en uzun cumleye oranla / mutlak (kirpilmis) uzunluk
  tfidf_mean, tfidf_sum_rel           : cumlenin ortalama TF-IDF'i / haber icinde en yuksege oranla toplam TF-IDF
  centroid_cos                        : haber merkezi (tum cumlelerin TF-IDF toplami) ile kosinus benzerligi
  textrank                            : cumle benzerlik grafiginde PageRank merkeziligi (haber icinde max=1)
  has_number, number_density          : sayi/yuzde/ay adi var mi; sayi sayisi / kelime sayisi
  jaccard_first, jaccard_title        : ilk cumle / baslik ile Jaccard
  title_cos                           : baslikla TF-IDF kosinus benzerligi
  capital_ratio                       : cumle ici buyuk harfle baslayan kelime orani (ozel isim vekili)
  has_quote                           : tirnakli alinti var mi
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np

from .tokenizer_bpe import BPETokenizer, SPECIAL_TOKENS, EOW, tr_lower

FEATURE_NAMES = ["position", "inv_rank", "is_first", "length_rel", "length_abs", "tfidf_mean", "tfidf_sum_rel",
                 "centroid_cos", "textrank", "has_number", "number_density", "jaccard_first", "jaccard_title",
                 "title_cos", "capital_ratio", "has_quote"]
_NUM_RE = re.compile(
    r"\d|%|\byüzde\b|\b(ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık)\b"
)
_QUOTES = '"“”«»'


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _norm(v: Dict[int, float]) -> float:
    return math.sqrt(sum(x * x for x in v.values()))


def _cosine(a: Dict[int, float], b: Dict[int, float], na: float, nb: float) -> float:
    if not na or not nb:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items()) / (na * nb)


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

    def _tfidf(self, ids: Sequence[int]) -> Dict[int, float]:
        return {t: c * self.idf.get(t, self.default_idf) for t, c in Counter(ids).items()}

    def _textrank(self, vecs: List[Dict[int, float]], norms: List[float], d: float = 0.85, iters: int = 30) -> np.ndarray:
        n = len(vecs)
        if n == 1:
            return np.ones(1)
        S = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                S[i, j] = S[j, i] = _cosine(vecs[i], vecs[j], norms[i], norms[j])
        rows = S.sum(axis=1, keepdims=True)
        P = np.divide(S, rows, out=np.full_like(S, 1.0 / n), where=rows > 0)   # satir-stokastik
        r = np.full(n, 1.0 / n)
        for _ in range(iters):
            r = (1 - d) / n + d * (P.T @ r)
        return r / (r.max() or 1.0)

    def transform(self, sentences: Sequence[str], title: str = "") -> np.ndarray:
        n = len(sentences)
        ids = [self._content_ids(s) for s in sentences]
        total = sum(len(x) for x in ids) or 1
        tf_doc = Counter(t for x in ids for t in x)
        max_len = max((len(x) for x in ids), default=1) or 1
        first = set(ids[0]) if n else set()
        title_ids = self._content_ids(title) if title else []
        title_set = set(title_ids)

        vecs = [self._tfidf(x) for x in ids]
        norms = [_norm(v) for v in vecs]
        centroid: Dict[int, float] = Counter()
        for v in vecs:
            for t, w in v.items():
                centroid[t] += w
        c_norm = _norm(centroid)
        title_vec = self._tfidf(title_ids)
        t_norm = _norm(title_vec)
        rank = self._textrank(vecs, norms) if n else np.zeros(0)

        tfidf_sum = []
        for x in ids:
            tfidf_sum.append(sum((tf_doc[t] / total) * self.idf.get(t, self.default_idf) for t in x))
        max_sum = max(tfidf_sum, default=1.0) or 1.0

        X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
        for i, (s, x) in enumerate(zip(sentences, ids)):
            words = re.findall(r"\w+", s)
            X[i, 0] = 1.0 - i / max(n, 1)
            X[i, 1] = 1.0 / (i + 1)
            X[i, 2] = 1.0 if i == 0 else 0.0
            X[i, 3] = len(x) / max_len
            X[i, 4] = min(len(x) / 60.0, 2.0)
            X[i, 5] = tfidf_sum[i] / len(x) if x else 0.0
            X[i, 6] = tfidf_sum[i] / max_sum
            X[i, 7] = _cosine(vecs[i], centroid, norms[i], c_norm)
            X[i, 8] = rank[i]
            X[i, 9] = 1.0 if _NUM_RE.search(tr_lower(s)) else 0.0
            X[i, 10] = len(re.findall(r"\d+", s)) / max(len(words), 1)
            X[i, 11] = _jaccard(set(x), first)
            X[i, 12] = _jaccard(set(x), title_set)
            X[i, 13] = _cosine(vecs[i], title_vec, norms[i], t_norm)
            X[i, 14] = sum(1 for w in words[1:] if w[0].isupper()) / max(len(words) - 1, 1)
            X[i, 15] = 1.0 if any(q in s for q in _QUOTES) else 0.0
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
        if d.get("features") != FEATURE_NAMES:
            raise ValueError("idf.json eski ozellik surumunden; egitimi yeniden calistir.")
        v = cls(tokenizer)
        v.default_idf = d["default_idf"]
        v.idf = {int(k): val for k, val in d["idf"].items()}
        return v
