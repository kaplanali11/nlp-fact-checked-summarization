"""Hafta 12: e5 + Türkçe BM25 hibrit retriever (K1'in semantic_matcher.py'sinden uyarlandı).

K1 (Melih Aydın) `HybridSemanticRetriever` + `TurkishBM25Retriever` mantığının, K4'ün
`Retriever` protokolüne (rank / scores) bağımlılıksız (sentence-transformers gerekmez) aktarımı.

Skor = alpha * kosinüs(e5 gömmeleri) + (1 - alpha) * BM25_doygun
  - e5 ön ekleri: özet cümlesi "query: ", kaynak pencere "passage: "
  - BM25: Türkçe kök (ilk 5 harf), aksan katlama, işlev sözcüğü atma, BM25+ IDF,
    doygun ölçek s / (s + sat_k) -> [0, 1) (min-max değil; zayıf tek eşleşme 1.0'a fırlamaz)

Neden (reports/hafta12_stres_kural_nli.md, Bölüm 4b): soyut stres setinde doğru kanıt cümlesini
1. sıraya koyma 0.911 (lexical) -> 0.946. K3'ün daha soyut yazmaya başlaması beklendiği için varsayılan.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Optional, Sequence, Tuple

from .text_utils import tr_lower

_LEXICAL_TOKEN_RE = re.compile(r"[a-zçğıöşüâîû]+(?:['’][a-zçğıöşüâîû]+)?|\d+(?:[.,]\d+)*")
_DIACRITIC_FOLD = str.maketrans("çğışöüâîû", "cgisouaiu")
_TR_STOPWORDS = frozenset({
    "ve", "ile", "bir", "bu", "su", "o", "da", "de", "ki", "icin", "gibi",
    "ama", "fakat", "ancak", "veya", "ya", "hem", "ise", "daha", "en", "cok",
    "az", "her", "hic", "tum", "bazi", "olan", "olarak", "oldu", "oldugu",
    "dedi", "var", "yok", "ne", "mi", "mu", "kadar", "sonra", "once",
    "gore", "uzerine", "tarafindan", "ilgili", "etti", "yapti", "olanlar",
})


def _top(scores: Sequence[float], k: int) -> List[int]:
    """Kararlı sıralama: eşitlikte önceki pencere (K1 ile birebir)."""
    return sorted(range(len(scores)), key=lambda j: (-float(scores[j]), j))[:k]


def tokenize_tr_lexical(text: str, stem_len: int = 5) -> List[str]:
    out: List[str] = []
    for tok in _LEXICAL_TOKEN_RE.findall(tr_lower(text or "")):
        stem = tok.split("'")[0].split("’")[0]
        if not stem:
            continue
        if stem[0].isdigit():
            out.append(stem.replace(",", "."))
            continue
        folded = stem.translate(_DIACRITIC_FOLD)
        if folded in _TR_STOPWORDS or len(folded) < 2:
            continue
        out.append(folded[:stem_len] if stem_len and len(folded) > stem_len else folded)
    return out


def bm25_scores(claims: Sequence[str], passages: Sequence[str], k1: float = 1.5, b: float = 0.15,
                sat_k: float = 2.5, stem_len: int = 5) -> List[List[float]]:
    docs = [tokenize_tr_lexical(p, stem_len) for p in passages]
    if not claims or not docs:
        return [[0.0] * len(docs) for _ in claims]
    lens = [len(d) for d in docs]
    avgdl = (sum(lens) / len(lens)) if sum(lens) > 0 else 1.0
    tfs = [Counter(d) for d in docs]
    df: Counter = Counter()
    for tf in tfs:
        df.update(tf.keys())
    n = len(docs)
    idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    out = []
    for c in claims:
        q = tokenize_tr_lexical(c, stem_len)
        row = []
        for j in range(n):
            denom = k1 * (1.0 - b + b * lens[j] / avgdl)
            s = sum(idf.get(t, 0.0) * (tfs[j][t] * (k1 + 1.0)) / (tfs[j][t] + denom) for t in q if tfs[j].get(t, 0))
            row.append(s / (s + sat_k) if s > 0 else 0.0)
        out.append(row)
    return out


class TurkishBM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.15, sat_k: float = 2.5, stem_len: int = 5) -> None:
        self.k1, self.b, self.sat_k, self.stem_len = k1, b, sat_k, stem_len

    def scores(self, hyps, windows):
        return bm25_scores(hyps, windows, self.k1, self.b, self.sat_k, self.stem_len)

    def rank(self, hyps, windows, top_k):
        if len(windows) <= top_k:
            return [list(range(len(windows))) for _ in hyps]
        return [_top(r, top_k) for r in self.scores(hyps, windows)]


class E5Embedder:
    """Saf transformers ile e5 gömmeleri (ortalama havuzlama + L2 normalize)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: Optional[str] = None,
                 batch_size: int = 32, max_length: int = 512) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.batch_size, self.max_length = batch_size, max_length
        e5 = "e5" in model_name.lower()
        self.qp, self.pp = ("query: ", "passage: ") if e5 else ("", "")

    def _encode(self, texts: Sequence[str], prefix: str):
        torch = self._torch
        vecs = []
        with torch.inference_mode():
            for s in range(0, len(texts), self.batch_size):
                enc = self.tokenizer([prefix + t for t in texts[s:s + self.batch_size]], padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).type_as(h)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                vecs.append(torch.nn.functional.normalize(v, p=2, dim=1).float().cpu())
        return torch.cat(vecs) if vecs else torch.zeros(0, 1)

    def encode_queries(self, texts):
        return self._encode(list(texts), self.qp)

    def encode_passages(self, texts):
        return self._encode(list(texts), self.pp)


class E5HybridRetriever:
    """alpha * e5 kosinüs + (1-alpha) * doygun BM25. Aynı pencere kümesi için gömmeler önbellekte."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", alpha: float = 0.75,
                 bm25_b: float = 0.15, device: Optional[str] = None, embedder=None) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha [0, 1] aralığında olmalı: {alpha}")
        self.alpha = alpha
        self.lexical = TurkishBM25Retriever(b=bm25_b)
        self._model_name, self._device, self._emb = model_name, device, embedder
        self._wkey: Optional[Tuple[str, ...]] = None
        self._wemb = None

    def _embedder(self):
        if self._emb is None:
            self._emb = E5Embedder(self._model_name, self._device)
        return self._emb

    def scores(self, hyps, windows):
        if not hyps or not windows:
            return [[] for _ in hyps]
        lex = self.lexical.scores(hyps, windows)
        if self.alpha == 0.0:
            return lex
        key = tuple(windows)
        if key != self._wkey:
            self._wemb, self._wkey = self._embedder().encode_passages(windows), key
        dense = (self._embedder().encode_queries(hyps) @ self._wemb.T).clamp(-1.0, 1.0).tolist()
        a = self.alpha
        return [[a * d + (1 - a) * l for d, l in zip(dr, lr)] for dr, lr in zip(dense, lex)]

    def rank(self, hyps, windows, top_k):
        if len(windows) <= top_k:
            return [list(range(len(windows))) for _ in hyps]
        return [_top(r, top_k) for r in self.scores(hyps, windows)]
