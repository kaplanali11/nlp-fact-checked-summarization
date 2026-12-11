"""Extractive TextRank baseline for Turkish text.

Does not train an AI model: ranks sentences by graph centrality and
returns selected original sentences in their original order.
"""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "için", "de", "da", "ki", "olarak",
    "olan", "ise", "daha", "çok", "en", "gibi", "her", "sonra", "ile", "hem",
}


def turkish_lower(text: str) -> str:
    # Python lowercase alone transforms İ into i + combining dot.
    return text.replace("İ", "i").replace("I", "ı").lower()


def tokenize_turkish(text: str) -> list[str]:
    return [w for w in re.findall(r"[^\W_]+", turkish_lower(text), re.UNICODE)
            if w not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Lightweight punctuation-based sentence splitter."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def textrank_sentence_scores(sentences: list[str], damping: float = 0.85) -> list[float]:
    if not sentences:
        return []
    if len(sentences) == 1:
        return [1.0]

    if not any(tokenize_turkish(sentence) for sentence in sentences):
        return [1.0 / len(sentences)] * len(sentences)

    matrix = TfidfVectorizer(
        tokenizer=tokenize_turkish,
        token_pattern=None,
        lowercase=False,
    ).fit_transform(sentences)
    similarity = cosine_similarity(matrix)
    np.fill_diagonal(similarity, 0.0)
    n = len(sentences)
    strength = similarity.sum(axis=1)
    if not np.any(strength):
        return [1.0 / n] * n

    # Weighted PageRank for a graph of sentences.
    ranks = np.full(n, 1.0 / n)
    for _ in range(100):
        outgoing = np.divide(ranks, strength, out=np.zeros_like(ranks), where=strength > 0)
        dangling_mass = ranks[strength == 0].sum()
        updated = (1.0 - damping) / n + damping * (
            similarity.T @ outgoing + dangling_mass / n
        )
        if np.abs(updated - ranks).sum() < 1e-10:
            ranks = updated
            break
        ranks = updated
    return ranks.tolist()


def summarize_textrank(text: str, sentence_count: int = 2) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(sentence_count, int) or isinstance(sentence_count, bool) or sentence_count < 1:
        raise ValueError("sentence_count must be at least 1")
    sentences = split_sentences(text)
    if len(sentences) <= sentence_count:
        return " ".join(sentences)
    scores = textrank_sentence_scores(sentences)
    selected = sorted(sorted(range(len(sentences)), key=lambda i: (-scores[i], i))[:sentence_count])
    return " ".join(sentences[i] for i in selected)
