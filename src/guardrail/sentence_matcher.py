"""
Rol: K4 - NLI Güvenlik Denetçisi
Görev: Özet cümlelerini kaynak metin pencereleriyle anlamsal olarak eşleştirmek.

Not: K1'in `chunk_text` fonksiyonu kelime sayısına göre böler ve cümleyi ortadan
kesebilir; NLI öncülü için uygun değil, bu yüzden burada cümle bazlı pencereleme var.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Union

from .retrieval import Retriever, LexicalRetriever
from .text_utils import tr_lower

# Küçük harfe çevrilmiş, noktalı kısaltmalar. Gerekirse genişlet.
_ABBREV = {
    "dr.", "prof.", "doç.", "yrd.", "av.", "sn.", "bkz.", "vb.", "vs.", "örn.",
    "yy.", "mah.", "cad.", "sok.", "no.", "tel.", "müh.", "uzm.", "gen.", "alb.",
    "çev.", "bk.", "t.c.", "a.ş.", "ltd.", "şti.", "mö.", "ms.", "st.", "yük.",
}
_INITIAL = re.compile(r"[A-ZÇĞİÖŞÜ]\.")  # "M. Kemal" gibi baş harfler
_BOUNDARY = re.compile(r'([.!?…]+["\'”’)\]]*)\s+')
_QUOTES = "\"'“”‘’()[]"


def split_sentences(text: str) -> List[str]:
    """Metni cümlelere böler.

    Bölmediği durumlar: kısaltmalar ("Dr."), baş harfler ("M."), sıra sayıları
    ("5. kat" - noktadan sonra küçük harf), ondalık/tarih ("3.5", "11.11.2026" -
    noktadan sonra boşluk olmadığı için zaten eşleşmez).
    """
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []

    sentences: List[str] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        punct = m.group(1)
        end = m.end(1)
        if punct.startswith("."):
            tokens = text[start:end].split()
            last = tokens[-1].strip(_QUOTES) if tokens else ""
            if tr_lower(last) in _ABBREV or _INITIAL.fullmatch(last):
                continue
            nxt = text[m.end():m.end() + 1]
            if nxt and nxt.islower():
                continue
        sentences.append(text[start:end].strip())
        start = m.end()

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def window_spans(n: int, size: int, stride: int) -> List[tuple]:
    """Pencerelerin kapsadığı cümle aralıkları [(başla, bitir_hariç), ...]."""
    if n == 0:
        return []
    if n <= size:
        return [(0, n)]
    starts = list(range(0, n - size + 1, max(stride, 1)))
    if starts[-1] != n - size:
        starts.append(n - size)
    return [(i, i + size) for i in starts]


def build_windows(sentences: List[str], size: int, stride: int) -> List[str]:
    """Kaynak cümlelerinden `size` cümlelik kayan pencereler üretir (son pencere dahil)."""
    return [" ".join(sentences[a:b]) for a, b in window_spans(len(sentences), size, stride)]


def source_sentences(text: str, splitter: str = "k4", chunker=None, max_tokens: Optional[int] = None) -> List[str]:
    """Kaynak metni cümlelere böler.

    splitter="k4": bu modülün split_sentences'ı. splitter="k1": K1'in split_sentences_tr'si
    (src/utils/chunker.py; unvan/adres/birim kısaltmalarını daha geniş tanır).
    `chunker` (K1 SentenceChunker) ve `max_tokens` verilirse tek başına bütçeyi aşan cümleler
    alt noktalama / token sınırından parçalanır (NLI'da sessiz kırpmayı önler).
    """
    if splitter == "k1":
        from ..utils.chunker import split_sentences_tr

        spans = split_sentences_tr((text or "").strip())
    elif splitter == "k4":
        spans = None
    else:
        raise ValueError(f"Bilinmeyen cümle bölücü: {splitter!r} (k4|k1)")
    if spans is None:
        sents = split_sentences(text)
        if chunker is None or not max_tokens:
            return sents
        from ..utils.chunker import SentenceSpan

        spans = [SentenceSpan(t, 0, len(t)) for t in sents]
    if chunker is None or not max_tokens:
        return [sp.text for sp in spans]
    out: List[str] = []
    for sp in spans:
        if chunker.count_tokens(sp.text) > max_tokens:
            out.extend(sub.text for sub in chunker._split_oversized_sentence(sp))
        else:
            out.append(sp.text)
    return out


def bounded_windows(sents: List[str], sizes: Sequence[int], stride: int,
                    chunker=None, max_tokens: Optional[int] = None) -> List[str]:
    """Çok ölçekli kayan pencereler; `max_tokens` verilirse bütçeyi aşan çok cümleli pencere,
    sığan en uzun alt pencereye kısaltılır (K1 & K4 Hafta 9, build_bounded_windows)."""
    windows: List[str] = []
    seen = set()
    for sz in sizes:
        for a, b in window_spans(len(sents), sz, stride):
            if chunker is not None and max_tokens and b - a > 1:
                while b - a > 1 and chunker.count_tokens(" ".join(sents[a:b])) > max_tokens:
                    b -= 1
            w = " ".join(sents[a:b])
            if w not in seen:
                seen.add(w)
                windows.append(w)
    return windows


def split_and_match(
    premise: str,
    hypothesis: str,
    window_size: Union[int, Sequence[int]] = (1, 3),
    stride: int = 1,
    top_k: int = 6,
    retriever: Optional[Retriever] = None,
    concat_top_k: int = 0,
    source_splitter: str = "k4",
    chunker=None,
    max_window_tokens: Optional[int] = None,
) -> List[Dict]:
    """Özeti (hipotez) cümlelere, kaynağı (öncül) pencerelere böl; eşleştir.

    `retriever` verilmezse sözcük (lexical) eşleştirme kullanılır; anlamsal/hibrit için
    retrieval.make_retriever("semantic"|"hybrid") ver.

    `source_splitter`, `chunker`, `max_window_tokens`: kaynak tarafı K1 entegrasyonu (bkz.
    source_sentences / bounded_windows). Özet cümleleri her zaman split_sentences ile bölünür.

    `concat_top_k` > 0 ise ek bir "birleşik pencere" eklenir: hipoteze en alakalı
    `concat_top_k` TEK kaynak cümlesi, kaynaktaki sırasıyla birleştirilir (window_id = -1).
    Bitişik olmayan cümlelere dağılmış bilgiyi ("X kupayı kazanan takımdaydı" + "X öldü")
    tek öncülde toplar; kalibrasyon setinde yanlış alarmları yarıya indirdi.

    Dönüş: [{"index": i, "hypothesis": <özet cümlesi>, "premises": [<en alakalı pencereler>],
             "window_ids": [<pencere indeksleri>]}, ...]
    Kaynak ya da özet boşsa boş liste döner.
    """
    hyps = split_sentences(hypothesis)
    sents = source_sentences(premise, source_splitter, chunker, max_window_tokens)
    sizes = [window_size] if isinstance(window_size, int) else list(window_size)
    # Çok ölçekli pencereler: uzun öncül NLI'yı seyreltir (birebir kopya cümle bile 3 cümlelik
    # pencerede entailment eşiğinin altına düşebiliyor), tek cümlelik pencere bunu önler.
    windows = bounded_windows(sents, sizes, stride, chunker, max_window_tokens)
    if not hyps or not windows:
        return []
    retriever = retriever or LexicalRetriever()
    ranked = retriever.rank(hyps, windows, top_k)
    out = [
        {"index": i, "hypothesis": h, "premises": [windows[j] for j in ids], "window_ids": list(ids)}
        for i, (h, ids) in enumerate(zip(hyps, ranked))
    ]
    if concat_top_k > 0 and len(sents) > 1:
        for m, ids in zip(out, retriever.rank(hyps, sents, concat_top_k)):
            m["premises"].append(" ".join(sents[j] for j in sorted(ids)))
            m["window_ids"].append(-1)
    return out
