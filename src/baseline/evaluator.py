"""Turkish word-level ROUGE F1 and unsmoothed corpus BLEU-4.

All scores are in [0, 1]. No stemming; punctuation is ignored.
"""
from collections import Counter
from nltk.translate.bleu_score import corpus_bleu, modified_precision
from .textrank import turkish_lower
import re


def metric_tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", turkish_lower(text), re.UNICODE)


def _f1(matched: int, candidate_total: int, reference_total: int) -> float:
    if not matched or not candidate_total or not reference_total:
        return 0.0
    precision = matched / candidate_total
    recall = matched / reference_total
    return 2 * precision * recall / (precision + recall)


def _rouge_n(candidate: list[str], reference: list[str], n: int) -> float:
    c = Counter(zip(*(candidate[i:] for i in range(n)))) if len(candidate) >= n else Counter()
    r = Counter(zip(*(reference[i:] for i in range(n)))) if len(reference) >= n else Counter()
    matched = sum((c & r).values())
    return _f1(matched, sum(c.values()), sum(r.values()))


def _lcs_len(candidate: list[str], reference: list[str]) -> int:
    prev = [0] * (len(reference) + 1)
    for token in candidate:
        current = [0]
        for j, ref_token in enumerate(reference, start=1):
            current.append(prev[j-1] + 1 if token == ref_token else max(current[-1], prev[j]))
        prev = current
    return prev[-1]


def rouge_scores(candidate: str, reference: str) -> dict[str, float]:
    if not isinstance(candidate, str) or not isinstance(reference, str):
        raise TypeError("candidate and reference must be strings")
    c, r = metric_tokens(candidate), metric_tokens(reference)
    return {
        "ROUGE-1": _rouge_n(c, r, 1),
        "ROUGE-2": _rouge_n(c, r, 2),
        "ROUGE-L": _f1(_lcs_len(c, r), len(c), len(r)),
    }


def corpus_bleu_score(candidates: list[str], references: list[str]) -> float:
    """Corpus BLEU-4 with one reference per candidate, without smoothing."""
    if len(candidates) != len(references):
        raise ValueError("candidates and references must have the same length")
    if not candidates:
        return 0.0
    hypotheses = [metric_tokens(text) for text in candidates]
    reference_sets = [[metric_tokens(text)] for text in references]
    # Standard unsmoothed BLEU is zero if any modified precision is zero.
    # This also avoids NLTK's tiny nonzero substitute for log(0).
    for n in range(1, 5):
        if not any(modified_precision(ref, hyp, n).numerator
                   for ref, hyp in zip(reference_sets, hypotheses)):
            return 0.0
    return float(corpus_bleu(reference_sets, hypotheses))


def bleu_score(candidate: str, reference: str) -> float:
    """Unsmoothed BLEU-4 for a single pair; use corpus_bleu_score for a dataset."""
    return corpus_bleu_score([candidate], [reference])
