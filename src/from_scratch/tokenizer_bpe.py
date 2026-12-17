"""
From-scratch Turkce metin isleme + BPE tokenizer.
YALNIZCA standart Python kullanir (torch/transformers/nltk/sklearn YOK).

- tr_lower          : Turkceye uygun kucuk harf (I -> i degil, I -> ı ; İ -> i)
- split_sentences   : kisaltma korumali cumle bolucu
- split_words       : kelime + noktalama ayristirici
- BPETokenizer      : Sennrich ve ark. (2016) BPE; train / encode_word / encode / decode / save / load
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

PAD, UNK, BOS, EOS, EOW = "<PAD>", "<UNK>", "<BOS>", "<EOS>", "</w>"
SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]


# ----------------------------------------------------------------------------- Turkce metin
def tr_lower(text: str) -> str:
    """Turkce kucuk harf donusumu: 'İ' -> 'i', 'I' -> 'ı' (Python'un varsayilani 'I' -> 'i' yapar)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


# Sonrasinda nokta gelse bile cumleyi BITIRMEYEN kisaltmalar
_ABBR = {
    "dr", "prof", "doç", "yrd", "uzm", "av", "müh", "mim", "sn", "sayın", "bkz", "örn", "vs", "vb",
    "yy", "no", "st", "mah", "cad", "sok", "bul", "org", "gen", "alb", "bşk", "tel", "apt", "ltd",
    "şti", "a.ş", "mr", "mrs", "ms", "öğr", "gör", "arş", "okt", "op", "dt", "ecz", "vet", "yzb", "tğm",
    "md", "sf", "pk", "kst", "krş", "çev", "hz", "yük", "ing", "alm", "fr",
}
_BOUNDARY = re.compile(r"([.!?…]+[\"”’')\]]*)\s+(?=[\"“‘'(\[]?[A-ZÇĞİÖŞÜ0-9])")


def split_sentences(text: str) -> List[str]:
    """Kisaltma ve bas harf (A. Yilmaz) korumali basit Turkce cumle bolucu."""
    sentences: List[str] = []
    for para in re.split(r"\n+", text.strip()):
        para = re.sub(r"[ \t]+", " ", para).strip()
        if not para:
            continue
        start = 0
        for m in _BOUNDARY.finditer(para):
            punct = m.group(1)
            prev = re.search(r"(\S+)$", para[start:m.start(1)])
            word = prev.group(1).strip("\"“‘'([").rstrip(".").lower() if prev else ""
            if punct.startswith(".") and (word in _ABBR or (len(word) == 1 and word.isalpha())):
                continue  # kisaltma / bas harf: cumle bitmedi
            sentences.append(para[start:m.end(1)].strip())
            start = m.end()
        tail = para[start:].strip()
        if tail:
            sentences.append(tail)
    return [s for s in sentences if s]


def split_words(text: str) -> List[str]:
    """Kucuk harfe cevirip kelime / sayi / tekil noktalama isaretlerine ayirir."""
    return re.findall(r"\w+|[^\w\s]", tr_lower(text), flags=re.UNICODE)


# ----------------------------------------------------------------------------- BPE
class BPETokenizer:
    def __init__(self) -> None:
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self._cache: Dict[str, List[str]] = {}

    # ---- yardimcilar
    @property
    def vocab_size(self) -> int:
        return len(self.token2id)

    @property
    def pad_id(self) -> int: return self.token2id[PAD]
    @property
    def unk_id(self) -> int: return self.token2id[UNK]
    @property
    def bos_id(self) -> int: return self.token2id[BOS]
    @property
    def eos_id(self) -> int: return self.token2id[EOS]
    @property
    def eow_id(self) -> int: return self.token2id[EOW]

    def _set_vocab(self, tokens: List[str]) -> None:
        self.token2id = {t: i for i, t in enumerate(tokens)}
        self.id2token = {i: t for t, i in self.token2id.items()}
        self.merge_ranks = {tuple(p): r for r, p in enumerate(self.merges)}
        self._cache = {}

    # ---- egitim
    def train(self, texts: Iterable[str], vocab_size: int = 4000, min_freq: int = 2, verbose: bool = False) -> "BPETokenizer":
        word_freq: Counter = Counter()
        for t in texts:
            word_freq.update(split_words(t))
        words = list(word_freq)
        freqs = [word_freq[w] for w in words]
        sym: List[List[str]] = [list(w) + [EOW] for w in words]
        alphabet = sorted({c for w in words for c in w})

        base = SPECIAL_TOKENS + [EOW] + alphabet
        max_merges = max(0, vocab_size - len(base))

        stats: Counter = Counter()
        where: Dict[Tuple[str, str], set] = defaultdict(set)
        for i, s in enumerate(sym):
            for pair in zip(s, s[1:]):
                stats[pair] += freqs[i]
                where[pair].add(i)

        merges: List[Tuple[str, str]] = []
        while len(merges) < max_merges and stats:
            pair, count = max(stats.items(), key=lambda kv: (kv[1], kv[0]))
            if count < min_freq:
                break
            merges.append(pair)
            new_sym = pair[0] + pair[1]
            for i in list(where[pair]):
                s, f = sym[i], freqs[i]
                for p in zip(s, s[1:]):          # eski katkilari cikar
                    stats[p] -= f
                    if stats[p] <= 0:
                        del stats[p]
                out, j = [], 0
                while j < len(s):
                    if j < len(s) - 1 and s[j] == pair[0] and s[j + 1] == pair[1]:
                        out.append(new_sym); j += 2
                    else:
                        out.append(s[j]); j += 1
                sym[i] = out
                for p in zip(out, out[1:]):      # yeni katkilari ekle
                    stats[p] += f
                    where[p].add(i)
            where.pop(pair, None)
            stats.pop(pair, None)
            if verbose and len(merges) % 200 == 0:
                print(f"  [BPE] {len(merges)} birlestirme, son: {pair} x{count}")

        self.merges = merges
        tokens = list(base)
        seen = set(tokens)
        for a, b in merges:
            if a + b not in seen:
                tokens.append(a + b)
                seen.add(a + b)
        self._set_vocab(tokens)
        return self

    # ---- kodlama
    def encode_word(self, word: str) -> List[str]:
        """Tek (kucuk harfli) kelimeyi BPE alt-kelime token'larina boler; sonuncu token '</w>' ile biter."""
        if word in self._cache:
            return self._cache[word]
        s = list(word) + [EOW]
        while len(s) > 1:
            best, best_rank = None, None
            for pair in zip(s, s[1:]):
                r = self.merge_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = pair, r
            if best is None:
                break
            out, j = [], 0
            while j < len(s):
                if j < len(s) - 1 and (s[j], s[j + 1]) == best:
                    out.append(s[j] + s[j + 1]); j += 2
                else:
                    out.append(s[j]); j += 1
            s = out
        self._cache[word] = s
        return s

    def tokenize(self, text: str) -> List[str]:
        toks: List[str] = []
        for w in split_words(text):
            toks.extend(self.encode_word(w))
        return toks

    def encode(self, text: str, add_special: bool = False) -> List[int]:
        ids = [self.token2id.get(t, self.unk_id) for t in self.tokenize(text)]
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        parts: List[str] = []
        for i in ids:
            tok = self.id2token.get(int(i), UNK)
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            parts.append(tok)
        text = "".join(parts).replace(EOW, " ")
        text = re.sub(r"\s+([.,;:!?%)\]])", r"\1", text)
        return re.sub(r"\s+", " ", text).strip()

    # ---- kaydet / yukle
    def save(self, path: str) -> None:
        data = {
            "type": "bpe",
            "special_tokens": SPECIAL_TOKENS,
            "end_of_word": EOW,
            "vocab": self.token2id,
            "merges": [list(p) for p in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.merges = [tuple(p) for p in data["merges"]]
        vocab: Dict[str, int] = data["vocab"]
        tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        tok._set_vocab(tokens)
        return tok
