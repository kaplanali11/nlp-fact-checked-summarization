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


def split_and_match(
    premise: str,
    hypothesis: str,
    window_size: Union[int, Sequence[int]] = (1, 3),
    stride: int = 1,
    top_k: int = 6,
    retriever: Optional[Retriever] = None,
    concat_top_k: int = 0,
) -> List[Dict]:
    """Özeti (hipotez) cümlelere, kaynağı (öncül) pencerelere böl; eşleştir.

    `retriever` verilmezse sözcük (lexical) eşleştirme kullanılır; anlamsal/hibrit için
    retrieval.make_retriever("semantic"|"hybrid") ver.

    `concat_top_k` > 0 ise ek bir "birleşik pencere" eklenir: hipoteze en alakalı
    `concat_top_k` TEK kaynak cümlesi, kaynaktaki sırasıyla birleştirilir (window_id = -1).
    Bitişik olmayan cümlelere dağılmış bilgiyi ("X kupayı kazanan takımdaydı" + "X öldü")
    tek öncülde toplar; kalibrasyon setinde yanlış alarmları yarıya indirdi.

    Dönüş: [{"index": i, "hypothesis": <özet cümlesi>, "premises": [<en alakalı pencereler>],
             "window_ids": [<pencere indeksleri>]}, ...]
    Kaynak ya da özet boşsa boş liste döner.
    """
    hyps = split_sentences(hypothesis)
    sents = split_sentences(premise)
    sizes = [window_size] if isinstance(window_size, int) else list(window_size)
    # Çok ölçekli pencereler: uzun öncül NLI'yı seyreltir (birebir kopya cümle bile 3 cümlelik
    # pencerede entailment eşiğinin altına düşebiliyor), tek cümlelik pencere bunu önler.
    windows: List[str] = []
    for sz in sizes:
        for w in build_windows(sents, sz, stride):
            if w not in windows:
                windows.append(w)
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
