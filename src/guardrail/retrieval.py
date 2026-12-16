"""Hafta 9 (K1 & K4): özet cümlesi -> kaynak pencere eşleştirme (semantic search).

Dört strateji, hepsi aynı arayüzü paylaşır:
    rank(hyps, windows, top_k) -> her hipotez için en alakalı pencere İNDEKSLERİ

- LexicalRetriever     : Türkçe kök (ilk 5 harf) örtüşmesi. VARSAYILAN. Hızlı, bağımlılıksız.
- TurkishBM25Retriever : Türkçe Okapi BM25 (IDF, stopword, sayı koruma). K1'in semantic_matcher.py
                         modülünden taşındı; b=0.75 (asıl görevde b=0.15'ten iyi çıktı).
- SemanticRetriever    : çok dilli cümle gömmeleri (sentence-transformers) + kosinüs benzerliği.
- HybridRetriever      : anlamsal + sözcüksel skorların min-max normalize ağırlıklı toplamı.

Seçim (reports/retrieval_k1k4_comparison.md, 348 etiketli K3 cümlesi, uçtan uca F1):
lexical 0.800 · bm25(b=0.75) 0.780 · hybrid 0.787 · semantic 0.774. Farklar 1-3 cümle;
hız ve sadelik nedeniyle varsayılan lexical.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Optional, Protocol, Sequence

from .text_utils import content_stems


class Retriever(Protocol):
    def rank(self, hyps: Sequence[str], windows: Sequence[str], top_k: int) -> List[List[int]]: ...


def _top(scores: Sequence[float], k: int) -> List[int]:
    return sorted(range(len(scores)), key=lambda j: scores[j], reverse=True)[:k]


class LexicalRetriever:
    def scores(self, hyps: Sequence[str], windows: Sequence[str]) -> List[List[float]]:
        stems = [content_stems(w) for w in windows]
        out = []
        for h in hyps:
            hs = content_stems(h)
            out.append([len(hs & s) / len(hs) if hs else 0.0 for s in stems])
        return out

    def rank(self, hyps, windows, top_k):
        if len(windows) <= top_k:
            return [list(range(len(windows))) for _ in hyps]
        return [_top(row, top_k) for row in self.scores(hyps, windows)]


class SemanticRetriever:
    """Gömme modeli tembel yüklenir; aynı pencere kümesi için gömmeler önbelleğe alınır."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: Optional[str] = None,
        encoder=None,
    ) -> None:
        """`encoder`: `.encode(texts, normalize_embeddings=True, ...)` sunan herhangi bir nesne
        (testlerde model indirmeden sahte gömme vermek için). Verilmezse SentenceTransformer yüklenir."""
        if encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "SemanticRetriever için `pip install sentence-transformers` gerekir "
                    "(ya da GuardrailConfig.retriever='lexical' kullan)."
                ) from e
            encoder = SentenceTransformer(model_name, device=device)
        self.model = encoder
        self._cache_key: Optional[tuple] = None
        self._cache_emb = None

    def _encode(self, texts: Sequence[str]):
        import numpy as np

        emb = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True,
                                show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def scores(self, hyps: Sequence[str], windows: Sequence[str]) -> List[List[float]]:
        key = tuple(windows)
        if key != self._cache_key:
            self._cache_emb, self._cache_key = self._encode(windows), key
        return (self._encode(hyps) @ self._cache_emb.T).tolist()

    def rank(self, hyps, windows, top_k):
        if len(windows) <= top_k:
            return [list(range(len(windows))) for _ in hyps]
        return [_top(row, top_k) for row in self.scores(hyps, windows)]


class HybridRetriever:
    def __init__(self, semantic: SemanticRetriever, lexical: Optional[LexicalRetriever] = None,
                 alpha: float = 0.5) -> None:
        self.semantic, self.lexical, self.alpha = semantic, lexical or LexicalRetriever(), alpha

    @staticmethod
    def _norm(row: Sequence[float]) -> List[float]:
        lo, hi = min(row), max(row)
        return [0.0 if hi == lo else (x - lo) / (hi - lo) for x in row]

    def rank(self, hyps, windows, top_k):
        if len(windows) <= top_k:
            return [list(range(len(windows))) for _ in hyps]
        sem, lex = self.semantic.scores(hyps, windows), self.lexical.scores(hyps, windows)
        a = self.alpha
        return [
            _top([a * s + (1 - a) * l for s, l in zip(self._norm(sr), self._norm(lr))], top_k)
            for sr, lr in zip(sem, lex)
        ]


# ----------------------------------------------------------------- Türkçe BM25
# K1 & K4 Hafta 9 (K1'in semantic_matcher.py modülünden taşındı, varsayılan b 0.75'e çekildi).
_LEX_TOKEN = re.compile(r"[a-zçğıöşüâîû]+(?:['’][a-zçğıöşüâîû]+)?|\d+(?:[.,]\d+)*")
_FOLD = str.maketrans("çğışöüâîû", "cgisouaiu")
_TR_STOPWORDS = frozenset({
    "ve", "ile", "bir", "bu", "su", "o", "da", "de", "ki", "icin", "gibi",
    "ama", "fakat", "ancak", "veya", "ya", "hem", "ise", "daha", "en", "cok",
    "az", "her", "hic", "tum", "bazi", "olan", "olarak", "oldu", "oldugu",
    "dedi", "var", "yok", "ne", "mi", "mu", "kadar", "sonra", "once",
    "gore", "uzerine", "tarafindan", "ilgili", "etti", "yapti", "olanlar",
})


def tokenize_tr_lexical(text: str, stem_len: int = 5) -> List[str]:
    """Türkçe sözcük kökleri (aksansız, ilk `stem_len` harf) + sayılar (kesilmeden), stopword'süz."""
    lowered = (text or "").replace("İ", "i").replace("I", "ı").lower()
    out: List[str] = []
    for tok in _LEX_TOKEN.findall(lowered):
        stem = tok.split("'")[0].split("’")[0]
        if not stem:
            continue
        if stem[0].isdigit():
            out.append(stem.replace(",", "."))
            continue
        folded = stem.translate(_FOLD)
        if folded in _TR_STOPWORDS or len(folded) < 2:
            continue
        out.append(folded[:stem_len] if stem_len and len(folded) > stem_len else folded)
    return out


class TurkishBM25Retriever:
    """Okapi BM25; skorlar s / (s + sat_k) ile [0, 1) aralığına doygun ölçeklenir."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, sat_k: float = 2.5, stem_len: int = 5) -> None:
        self.k1, self.b, self.sat_k, self.stem_len = k1, b, sat_k, stem_len

    def scores(self, hyps: Sequence[str], windows: Sequence[str]) -> List[List[float]]:
        docs = [tokenize_tr_lexical(w, self.stem_len) for w in windows]
        n = len(docs)
        if not n:
            return [[] for _ in hyps]
        lens = [len(d) for d in docs]
        avgdl = (sum(lens) / n) if sum(lens) else 1.0
        tfs = [Counter(d) for d in docs]
        df: Counter = Counter()
        for tf in tfs:
            df.update(tf.keys())
        # Az pencerede negatif çıkmasın diye BM25+ tarzı pozitif IDF
        idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        out = []
        for h in hyps:
            q = tokenize_tr_lexical(h, self.stem_len)
            row = []
            for tf, dl in zip(tfs, lens):
                denom = self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                s = sum(idf.get(t, 0.0) * tf[t] * (self.k1 + 1.0) / (tf[t] + denom) for t in q if tf.get(t))
                row.append(s / (s + self.sat_k) if s > 0 else 0.0)
            out.append(row)
        return out

    def rank(self, hyps, windows, top_k):
        if len(windows) <= top_k:
            return [list(range(len(windows))) for _ in hyps]
        # eşitlikte önce gelen pencere (kararlı sıralama)
        return [sorted(range(len(r)), key=lambda j: (-r[j], j))[:top_k] for r in self.scores(hyps, windows)]


def make_retriever(kind: str, **kw) -> Retriever:
    kind = (kind or "lexical").lower()
    if kind == "lexical":
        return LexicalRetriever()
    if kind == "bm25":
        return TurkishBM25Retriever(**kw)
    sem = SemanticRetriever(**kw)
    if kind == "semantic":
        return sem
    if kind == "hybrid":
        return HybridRetriever(sem)
    raise ValueError(f"Bilinmeyen retriever: {kind!r} (lexical|bm25|semantic|hybrid)")
