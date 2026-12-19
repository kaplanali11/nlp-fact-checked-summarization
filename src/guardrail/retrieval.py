"""Hafta 9 (K1 & K4): özet cümlesi -> kaynak pencere eşleştirme (semantic search).

Üç strateji, hepsi aynı arayüzü paylaşır:
    rank(hyps, windows, top_k) -> her hipotez için en alakalı pencere İNDEKSLERİ

- LexicalRetriever : Türkçe kök (ilk 5 harf) örtüşmesi. Hızlı, bağımlılıksız; eş anlamlıda zayıf.
- SemanticRetriever: çok dilli cümle gömmeleri (sentence-transformers) + kosinüs benzerliği.
- HybridRetriever  : ikisinin normalize skorlarının ağırlıklı toplamı (varsayılan öneri).
"""
from __future__ import annotations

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
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "SemanticRetriever için `pip install sentence-transformers` gerekir "
                "(ya da GuardrailConfig.retriever='lexical' kullan)."
            ) from e
        self.model = SentenceTransformer(model_name, device=device)
        self._cache_key: Optional[tuple] = None
        self._cache_emb = None

    def _encode(self, texts: Sequence[str]):
        return self.model.encode(list(texts), convert_to_tensor=True, normalize_embeddings=True,
                                 show_progress_bar=False)

    def scores(self, hyps: Sequence[str], windows: Sequence[str]) -> List[List[float]]:
        key = tuple(windows)
        if key != self._cache_key:
            self._cache_emb, self._cache_key = self._encode(windows), key
        sim = self._encode(hyps) @ self._cache_emb.T
        return sim.cpu().tolist()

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


def make_retriever(kind: str, **kw) -> Retriever:
    kind = (kind or "lexical").lower()
    if kind == "lexical":
        return LexicalRetriever()
    if kind in ("e5_hybrid", "bm25"):
        # Hafta 12: K1'in e5 + Türkçe BM25 hibriti (bkz. hybrid_retrieval.py)
        from .hybrid_retrieval import E5HybridRetriever, TurkishBM25Retriever
        if kind == "bm25":
            return TurkishBM25Retriever()
        return E5HybridRetriever(model_name=kw.get("model_name") or "intfloat/multilingual-e5-small",
                                 alpha=kw.get("alpha", 0.75))
    sem = SemanticRetriever(**kw)
    if kind == "semantic":
        return sem
    if kind == "hybrid":
        return HybridRetriever(sem)
    raise ValueError(f"Bilinmeyen retriever: {kind!r} (lexical|semantic|hybrid|e5_hybrid|bm25)")
