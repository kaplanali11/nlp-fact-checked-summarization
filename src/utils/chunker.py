"""
HAFTA 8 - K1: CÜMLE TABANLI PARÇALAMA (CHUNKING) MODÜLÜ

Uzun Türkçe haber metinlerini, hedef modelin bağlam penceresini aşmayacak şekilde
cümle sınırlarını koruyarak parçalara böler. Gerçek tokenizer ile kesin sayım yapar.

TEMEL VARSAYIM: Haberler ters piramit yapısındadır; önemli bilgi başta, son kısımlar
çoğunlukla ikincil/alakasızdır. Bu varsayım --lead-bias analiziyle ölçülür.

KULLANIM MODLARI
  1) ÖZETLEME girdisi (LEAD modu, K3 / K5 - mT5):
       chunker = SentenceChunker(tokenizer, max_tokens=1024, overlap_sentences=0)
       lead = chunker.lead(text)              # = chunk_text(text, max_chunks=1)[0]
     Cümleleri baştan bütçe dolana kadar alır, yarım cümle bırakmaz. Doküman zaten
     sığıyorsa tüm metni döndürür. Tüm chunk'ları özetleyip birleştirmek ikincil
     kısımları da özete sokar; bu yüzden varsayılan özetleme yolu LEAD'dir.
     Not: Fine-tuning eğitim setinde veri çoğaltmak için KULLANILMAZ (bir haberi
     bölüp aynı kısa özeti her parçaya kopyalamak halüsinasyon öğretir).
  2) NLI pasaj üretimi (TAM mod, K4 / Hafta 9):
       chunker = SentenceChunker(nli_tokenizer, max_tokens=320, overlap_sentences=1)
       chunks = chunker.chunk_text(text)      # tüm metin
     Özet cümlesi metnin ortasındaki bir bilgiye dayanıyorsa yalnızca baş kısımla
     doğrulamak yanlış alarm üretir; NLI için tüm kaynak taranmalıdır.
     !! max_tokens, K4'ün NLI modelinin KENDİ tokenizer'ı ile sayılmalıdır
        (--model <NLI modeli>). mT5 tokenizer'ıyla sayılan 320, BERT tabanlı bir
        tokenizer'da farklı çıkar. --pair-limit ile özet cümlesine yer kaldığını doğrulayın.

ÇIKTI ŞEMASI (TextChunk): chunk_id, text, token_count (ön ek ve özel token DAHİL),
  sentence_start/end (cümle indeksi), sentence_count, char_start/char_end, overlap_sentences,
  was_hard_split, position (başlangıcın metindeki göreli konumu; 0 = baş, 1 = son).
  Ofsetler text.strip() üzerindedir; chunk metni cümlelerin tek boşlukla birleşimidir
  (cleaning.py boşlukları zaten tek boşluğa indirdiği için orijinalin dilimidir).

ÇALIŞTIRMA
  python src/utils/chunker.py --self-test                   # birim testleri (model indirir)
  python src/utils/chunker.py --self-test --model dummy     # yalnızca model gerektirmeyen testler
  python src/utils/chunker.py --analyze --splits val test
  python src/utils/chunker.py --analyze --splits train --sample 20000
  python src/utils/chunker.py --lead-bias --bias-sample 10000
  python src/utils/chunker.py --demo 5 --max-chunks 1
  python src/utils/chunker.py --analyze --splits test --max-tokens 320 --pair-limit 512 --model <NLI modeli>
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_MODEL = "savasy/mt5-mlsum-turkish-summarization"
SPLIT_FILES = {"train": "train_clean.csv", "val": "val_clean.csv", "test": "test_clean.csv"}

# -----------------------------------------------------------------------------
# TÜRKÇE CÜMLE BÖLÜMLEYİCİ
# -----------------------------------------------------------------------------
# 1) Unvan / adres / kurum kısaltmaları: sonrasında ne gelirse gelsin cümleyi BİTİRMEZ.
TR_TITLES = frozenset({
    "prof", "dr", "doç", "yrd", "ard", "uzm", "op", "dt", "ecz", "vet",
    "av", "müh", "mim", "öğr", "gör", "arş", "okt", "bşk",
    "yard", "gen", "org", "korg", "tümg", "tuğg", "alb", "yb", "bnb",
    "yzb", "ütğm", "tğm", "ast", "çvş", "onb", "hz", "st", "mr", "mrs", "ms",
    "bkz", "örn", "krş", "çev",
    "tel", "mah", "cad", "sok", "sk", "apt", "bul",
    "ltd", "şti", "inc", "corp", "co",
})
# 2) Referans kısaltmaları: sonrasında küçük harf VEYA rakam gelirse cümle devam eder
#    ("No. 5", "Md. 12"). Büyük harf gelirse cümle sonu sayılır.
TR_REFERENCE_ABBR = frozenset({"no", "md", "mad", "sf", "sh", "sy", "pk", "bl", "faks"})
# 3) Zayıf kısaltmalar / birimler: cümle sonunda çok sık geçer ("35 TL. Euro 38 TL.").
#    Yalnızca sonrasında KÜÇÜK harf geliyorsa cümle devam eder.
TR_WEAK_ABBR = frozenset({
    "vs", "vb", "vd", "yy", "dk", "sn",
    "km", "cm", "mm", "kg", "gr", "lt", "ml", "tl",
})

# Birden çok nokta içeren ve cümle sonu değilse bölünmemesi gereken kalıplar
TR_MULTI_DOT_NO_SPLIT = frozenset({
    "t.c.", "t.b.m.m.", "a.b.d.", "b.m.", "m.ö.", "m.s.", "v.b.", "v.s.",
})

# "1. Dünya Savaşı", "21. Yüzyıl" gibi büyük harfle devam eden sıra tamlamaları
ORDINAL_FOLLOWERS = frozenset({
    "yüzyıl", "yüzyılda", "yüzyılın", "yüzyıla", "dünya", "lig", "ligde",
    "ligin", "ağır", "asliye", "idare", "bölge", "ordu", "tugay", "kolordu",
    "sınıf", "dönem", "bölüm", "madde", "fıkra", "kat", "uluslararası",
    "geleneksel", "olağan", "olağanüstü", "amatör", "derece", "tur",
    "sıra", "kez", "defa", "etap", "çeyrek", "yarı",
    # Aylar ("29. Ekim" nadirdir ama korunur)
    "ocak", "şubat", "mart", "nisan", "mayıs", "haziran",
    "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık",
})

# Aday bölme noktası: cümle sonu noktalama + isteğe bağlı kapanış tırnak/parantez + boşluk(lar)
_CANDIDATE_SPLIT_RE = re.compile(r'([.!?…]+)(["\'”’\)\]]*)(\s+)')
_TOKEN_BEFORE_RE = re.compile(r'([^\s"\'“‘\(\[]+)$')
_FIRST_WORD_AFTER_RE = re.compile(r'^["\'“‘\(\[]*([A-Za-zÇĞİÖŞÜçğıöşü]+)')


def _tr_lower(text: str) -> str:
    """Türkçe büyük I/İ harflerini doğru küçültür (uzunluk korunur)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


@dataclass(frozen=True)
class SentenceSpan:
    text: str
    start: int
    end: int


def split_sentences_tr(text: str) -> List[SentenceSpan]:
    """
    Türkçe haber/duyuru metnini karakter aralıklarını koruyarak cümlelere böler.
    Kısaltmalar (Prof. Dr., T.C.), ondalıklar, tarihler ve sıra sayıları korunur.
    """
    if not text or not text.strip():
        return []

    spans: List[SentenceSpan] = []
    sent_start = 0
    n = len(text)

    # Baştaki boşlukları atla
    while sent_start < n and text[sent_start].isspace():
        sent_start += 1

    for match in _CANDIDATE_SPLIT_RE.finditer(text):
        punct = match.group(1)
        ws_start = match.start(3)
        next_start = match.end(3)

        if next_start >= n:
            break

        should_split = True

        # Üç nokta (... veya …) ardından küçük harf geliyorsa bölme
        if punct == "…" or len(punct) >= 2 and set(punct) == {"."}:
            first_after = text[next_start:].lstrip('"\'“‘([')
            if first_after and first_after[0].islower():
                should_split = False

        # Tek nokta için kısaltma, baş harf ve sıra sayısı kontrolleri
        elif punct == ".":
            before_slice = text[sent_start:match.start(1)]
            m_before = _TOKEN_BEFORE_RE.search(before_slice)
            prev_raw = m_before.group(1) if m_before else ""
            prev_clean = _tr_lower(prev_raw.strip('"\'“‘([{'))

            after_slice = text[next_start:]
            after_stripped = after_slice.lstrip('"\'“‘([')
            first_ch = after_stripped[0] if after_stripped else ""
            m_after_word = _FIRST_WORD_AFTER_RE.match(after_slice)
            next_word_lower = _tr_lower(m_after_word.group(1)) if m_after_word else ""

            # 1) Çok noktalı kısaltmalar (T.C., A.B.D. vb.)
            full_with_dot = f"{prev_clean}."
            if full_with_dot in TR_MULTI_DOT_NO_SPLIT:
                should_split = False

            # 2) Unvan / adres / kurum kısaltmaları (Prof., Dr., Mah.): her zaman devam
            elif prev_clean in TR_TITLES:
                should_split = False

            # 3) Referans kısaltmaları (No., Md.): küçük harf veya rakam gelirse devam
            elif prev_clean in TR_REFERENCE_ABBR and (first_ch.islower() or first_ch.isdigit()):
                should_split = False

            # 4) Zayıf kısaltma / birim (TL., kg., vb.): yalnızca küçük harf gelirse devam
            elif prev_clean in TR_WEAK_ABBR and first_ch.islower():
                should_split = False

            # 5) İçinde nokta geçen başka kısaltmalar (örn. A.Ş., T.S.K.)
            #    Sonrasında küçük harf geliyorsa cümle devam ediyordur
            elif "." in prev_clean and first_ch.islower():
                should_split = False

            # 6) Tek harf + nokta ("M. Kemal", "A. Yılmaz")
            elif len(prev_clean) == 1 and prev_clean.isalpha():
                should_split = False

            # 7) Sıra sayıları ("1. madde", "21. yüzyıl", "3. Dünya")
            #    4 haneli yıllar (1000-2999) + büyük harf cümle sonu olabilir -> bölünür.
            elif prev_clean.isdigit():
                val = int(prev_clean)
                is_likely_year = 1000 <= val <= 2999
                if first_ch.islower():
                    should_split = False
                elif not is_likely_year and next_word_lower in ORDINAL_FOLLOWERS:
                    should_split = False

        if should_split:
            piece = text[sent_start:ws_start].strip()
            if piece:
                # Kırpılan baştaki/sondaki boşluklara göre kesin span hesapla
                real_start = text.find(piece, sent_start, ws_start)
                real_end = real_start + len(piece)
                spans.append(SentenceSpan(text=piece, start=real_start, end=real_end))
            sent_start = next_start

    # Kalan son cümle
    tail = text[sent_start:].strip()
    if tail:
        real_start = text.find(tail, sent_start)
        spans.append(SentenceSpan(text=tail, start=real_start, end=real_start + len(tail)))

    return spans


# -----------------------------------------------------------------------------
# CHUNK VERİ YAPISI VE CHUNKER SINIFI
# -----------------------------------------------------------------------------
@dataclass
class TextChunk:
    """K3 (özetleme), K4 (NLI pasaj eşleme) ve K5 (arayüz vurgusu) için ortak çıktı şeması."""

    chunk_id: int
    text: str
    token_count: int          # source_prefix ve özel tokenlar (EOS / CLS+SEP) DAHİL kesin sayı
    sentence_start: int       # Başlangıç cümle indeksi (0-tabanlı, dahil)
    sentence_end: int         # Bitiş cümle indeksi (hariç)
    sentence_count: int
    char_start: int           # text.strip() üzerinde başlangıç karakter indeksi
    char_end: int             # text.strip() üzerinde bitiş karakter indeksi
    overlap_sentences: int    # Önceki chunk'tan devralınan cümle sayısı
    was_hard_split: bool = False  # Tek cümle sınırı aştığı için içten bölündüyse True
    position: float = 0.0     # char_start / metin uzunluğu: 0 = baş, 1 = son


class SentenceChunker:
    """
    Gerçek Hugging Face tokenizer token sayılarına dayalı, cümle sınırlarını
    koruyan ve kesin bağlam sınırı garantisi veren metin parçalayıcı.
    """

    def __init__(
        self,
        tokenizer,
        max_tokens: int = 1024,
        overlap_sentences: int = 1,
        source_prefix: str = "",
        max_overlap_ratio: float = 0.40,
    ) -> None:
        if max_tokens < 16:
            raise ValueError(f"max_tokens en az 16 olmalıdır, verilen: {max_tokens}")
        if overlap_sentences < 0:
            raise ValueError(f"overlap_sentences negatif olamaz, verilen: {overlap_sentences}")
        if not (0.0 <= max_overlap_ratio < 1.0):
            raise ValueError(f"max_overlap_ratio [0.0, 1.0) aralığında olmalıdır: {max_overlap_ratio}")

        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences
        self.source_prefix = source_prefix
        self.max_overlap_ratio = max_overlap_ratio

        # Modelin özel token ve ön ek sabit maliyetini dinamik ölç
        # Örn. mT5: [EOS] -> 1 | BERTurk: [CLS, SEP] -> 2
        self._overhead_tokens = len(
            self.tokenizer(self.source_prefix, add_special_tokens=True, truncation=False)["input_ids"]
        )
        self.usable_budget = self.max_tokens - self._overhead_tokens
        if self.usable_budget < 8:
            raise ValueError(
                f"max_tokens ({max_tokens}) özel tokenlar ve source_prefix ({self._overhead_tokens}) "
                f"düşüldükten sonra çok küçük kalıyor."
            )

    def count_tokens(self, text: str) -> int:
        """source_prefix ve özel tokenlar DAHİL gerçek model girdi token sayısı."""
        return len(
            self.tokenizer(
                self.source_prefix + text,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
        )

    def _batch_raw_token_counts(self, texts: Sequence[str]) -> List[int]:
        """Özel tokensız hızlı tahmin için toplu token uzunlukları."""
        if not texts:
            return []
        enc = self.tokenizer(list(texts), add_special_tokens=False, truncation=False, padding=False)
        return [len(ids) for ids in enc["input_ids"]]

    def _split_oversized_sentence(self, span: SentenceSpan) -> List[SentenceSpan]:
        """
        Tek başına max_tokens sınırını aşan aşırı uzun bir cümleyi önce
        (; : ,) alt noktalama sınırlarından, hâlâ sığmıyorsa token sınırından böler.
        """
        text = span.text

        # 1. Aşama: alt noktalama (; : ,) sınırlarından parçalayıp paketlemeyi dene
        clause_matches = list(re.finditer(r'[;:,]\s+', text))
        if clause_matches:
            clauses: List[Tuple[str, int, int]] = []
            prev = 0
            for m in clause_matches:
                end = m.end()
                piece = text[prev:end].strip()
                if piece:
                    r_start = text.find(piece, prev, end)
                    clauses.append((piece, span.start + r_start, span.start + r_start + len(piece)))
                prev = end
            tail = text[prev:].strip()
            if tail:
                r_start = text.find(tail, prev)
                clauses.append((tail, span.start + r_start, span.start + r_start + len(tail)))

            if len(clauses) > 1:
                packed: List[SentenceSpan] = []
                buf_texts: List[str] = []
                buf_start = clauses[0][1]
                buf_end = clauses[0][2]

                for c_text, c_start, c_end in clauses:
                    candidate = " ".join(buf_texts + [c_text]) if buf_texts else c_text
                    if self.count_tokens(candidate) <= self.max_tokens:
                        if not buf_texts:
                            buf_start = c_start
                        buf_texts.append(c_text)
                        buf_end = c_end
                    else:
                        if buf_texts:
                            packed.append(SentenceSpan(" ".join(buf_texts), buf_start, buf_end))
                            buf_texts = []
                        if self.count_tokens(c_text) <= self.max_tokens:
                            buf_texts = [c_text]
                            buf_start = c_start
                            buf_end = c_end
                        else:
                            # Alt parça hâlâ çok uzunsa doğrudan token sınırından böl
                            packed.extend(
                                self._hard_token_split(SentenceSpan(c_text, c_start, c_end))
                            )
                if buf_texts:
                    packed.append(SentenceSpan(" ".join(buf_texts), buf_start, buf_end))
                return packed

        # 2. Aşama: doğrudan token sınırından böl
        return self._hard_token_split(span)

    def _chop_chars(self, text: str, start: int, end: int, base: int) -> List[SentenceSpan]:
        """Bütçeyi aşan boşluksuz dev parçayı karakter bazında ikiye bölerek sığdırır."""
        piece = text[start:end]
        if self.count_tokens(piece) <= self.max_tokens or end - start <= 1:
            return [SentenceSpan(piece, base + start, base + end)]
        mid = (start + end) // 2
        return self._chop_chars(text, start, mid, base) + self._chop_chars(text, mid, end, base)

    def _hard_token_split(self, span: SentenceSpan) -> List[SentenceSpan]:
        """Son çare: Fast tokenizer offset_mapping (veya kelime fallback) ile kesin token penceresi."""
        text = span.text
        # Sınırda ±1-2 token güvenlik payı bırakılır
        step_budget = max(8, self.usable_budget - 4)

        if getattr(self.tokenizer, "is_fast", False):
            enc = self.tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=True,
            )
            offsets: List[Tuple[int, int]] = enc["offset_mapping"]
            pieces: List[SentenceSpan] = []
            idx = 0
            total = len(offsets)

            while idx < total:
                end_idx = min(idx + step_budget, total)
                char_s = offsets[idx][0]
                char_e = offsets[end_idx - 1][1]

                # Kelime ortasında kesmemeye çalış (parça sonu boşluk değilse geri çek)
                if end_idx < total and char_e < len(text) and not text[char_e].isspace():
                    last_space = text.rfind(" ", char_s, char_e)
                    if last_space > char_s + (char_e - char_s) // 2:
                        char_e = last_space

                sub = text[char_s:char_e].strip()
                # Çok nadir genişleme durumu için kesin garanti kırpması
                while sub and self.count_tokens(sub) > self.max_tokens:
                    cut = sub.rfind(" ")
                    sub = sub[:cut].strip() if cut > 0 else sub[: max(1, len(sub) - 10)]

                if not sub:
                    # İlerlemeyi garanti et
                    char_e = max(offsets[end_idx - 1][1], char_s + 1)
                    sub = text[char_s:char_e].strip()

                real_s = text.find(sub, char_s)
                real_e = real_s + len(sub)
                pieces.append(SentenceSpan(sub, span.start + real_s, span.start + real_e))

                # Sonraki token indeksini gerçek bitiş karakterine göre ilerlet
                next_idx = idx + 1
                while next_idx < total and offsets[next_idx][0] < real_e:
                    next_idx += 1
                idx = next_idx

            return pieces

        # Slow tokenizer fallback: kelime bazlı bölme (ofsetler orijinal metnin diliminden gelir)
        pieces = []
        buf_start: Optional[int] = None
        buf_end = 0
        for m in re.finditer(r"\S+", text):
            a, b = m.start(), m.end()
            if buf_start is None:
                buf_start, buf_end = a, b
            elif self.count_tokens(text[buf_start:b]) <= self.max_tokens:
                buf_end = b
            else:
                pieces.append(SentenceSpan(text[buf_start:buf_end], span.start + buf_start, span.start + buf_end))
                buf_start, buf_end = a, b
        if buf_start is not None:
            pieces.append(SentenceSpan(text[buf_start:buf_end], span.start + buf_start, span.start + buf_end))

        # Tek kelimesi bile bütçeyi aşan parçaları karakter bazında böl
        final: List[SentenceSpan] = []
        for p in pieces:
            if self.count_tokens(p.text) > self.max_tokens:
                final.extend(self._chop_chars(p.text, 0, len(p.text), p.start))
            else:
                final.append(p)
        return final

    def _compute_next_start(
        self,
        chunk_start_idx: int,
        chunk_end_idx: int,
        sent_token_lens: Sequence[int],
    ) -> Tuple[int, int]:
        """
        Bir sonraki chunk'ın başlangıç cümle indeksini ve devralınan overlap sayısını hesaplar.
        Sonsuz döngüyü önlemek için en az 1 cümle ilerlemeyi, max_overlap_ratio sınırını ve
        "overlap + yeni cümle bütçeye sığmalı" kuralını zorlar (aksi halde yeni cümle
        getirmeyen, bir öncekinin içinde kalan yedek bir chunk üretilirdi).
        """
        if self.overlap_sentences <= 0 or chunk_end_idx - chunk_start_idx <= 1:
            return chunk_end_idx, 0

        max_ov_tokens = int(self.usable_budget * self.max_overlap_ratio)
        # chunk_start_idx + 1'den geriye gidilemez (ilerleme garantisi)
        min_next_start = chunk_start_idx + 1
        desired_start = max(min_next_start, chunk_end_idx - self.overlap_sentences)

        ov_start = desired_start
        while ov_start < chunk_end_idx:
            ov_tokens = sum(sent_token_lens[ov_start:chunk_end_idx])
            # Overlap bütçe oranını aşıyor VEYA overlap + sıradaki yeni cümle bütçeye sığmıyor
            too_big = ov_tokens > max_ov_tokens
            next_doesnt_fit = (
                chunk_end_idx < len(sent_token_lens)
                and ov_tokens + sent_token_lens[chunk_end_idx] > self.usable_budget
            )
            if not (too_big or next_doesnt_fit):
                break
            ov_start += 1

        return ov_start, chunk_end_idx - ov_start

    def chunk_text(self, text: str, max_chunks: Optional[int] = None) -> List[TextChunk]:
        """
        Tek bir metni bağlam penceresini aşmayan TextChunk listesine böler.

        max_chunks: None -> tüm metin (NLI modu). 1 -> yalnızca baştan ilk chunk (LEAD modu).
        """
        if max_chunks is not None and max_chunks < 1:
            raise ValueError("max_chunks >= 1 olmalı")
        if not text or not text.strip():
            return []

        cleaned = text.strip()
        doc_len = max(len(cleaned), 1)
        sentences = split_sentences_tr(cleaned)
        if not sentences:
            return []

        # HIZLI YOL: Metnin tamamı zaten max_tokens içine sığıyorsa tek parça döndür
        full_tokens = self.count_tokens(cleaned)
        if full_tokens <= self.max_tokens:
            return [
                TextChunk(
                    chunk_id=0,
                    text=cleaned,
                    token_count=full_tokens,
                    sentence_start=0,
                    sentence_end=len(sentences),
                    sentence_count=len(sentences),
                    char_start=sentences[0].start,
                    char_end=sentences[-1].end,
                    overlap_sentences=0,
                    was_hard_split=False,
                    position=round(sentences[0].start / doc_len, 4),
                )
            ]

        sent_lens = self._batch_raw_token_counts([s.text for s in sentences])
        chunks: List[TextChunk] = []
        n_sents = len(sentences)
        idx = 0
        pending_overlap = 0
        covered_end = 0  # şimdiye dek chunk'lara giren son cümle indeksi (hariç)

        while idx < n_sents:
            if max_chunks is not None and len(chunks) >= max_chunks:
                break
            start_idx = idx
            est_tokens = 0
            cur_end = idx

            # Cümleleri açgözlü (greedy) olarak bütçeye doldur
            while cur_end < n_sents:
                next_est = est_tokens + sent_lens[cur_end]
                candidate_text = " ".join(s.text for s in sentences[start_idx : cur_end + 1])

                # Sınırın %85'ini geçtiyse veya ilk cümleyse gerçek tokenizer ile doğrula
                if next_est > int(self.usable_budget * 0.85) or cur_end == start_idx:
                    real_tok = self.count_tokens(candidate_text)
                    if real_tok > self.max_tokens:
                        break
                    est_tokens = real_tok - self._overhead_tokens
                else:
                    est_tokens = next_est
                cur_end += 1

            # Tek bir cümle tek başına max_tokens sınırını aştı -> hard-split
            if cur_end == start_idx:
                oversized = sentences[start_idx]
                sub_spans = self._split_oversized_sentence(oversized)
                for sub in sub_spans:
                    tok_cnt = self.count_tokens(sub.text)
                    chunks.append(
                        TextChunk(
                            chunk_id=len(chunks),
                            text=sub.text,
                            token_count=tok_cnt,
                            sentence_start=start_idx,
                            sentence_end=start_idx + 1,
                            sentence_count=1,
                            char_start=sub.start,
                            char_end=sub.end,
                            overlap_sentences=0,
                            was_hard_split=True,
                            position=round(sub.start / doc_len, 4),
                        )
                    )
                idx = start_idx + 1
                covered_end = idx
                pending_overlap = 0
                continue

            # Normal cümle grubu chunk'ı oluştur ve kesin token sayısını doğrula
            chunk_text_str = " ".join(s.text for s in sentences[start_idx:cur_end])
            final_tokens = self.count_tokens(chunk_text_str)

            # Güvenlik ağı: birleşim sonrası nadir 1-2 token taşması olursa son cümleyi geri al
            while final_tokens > self.max_tokens and cur_end > start_idx + 1:
                cur_end -= 1
                chunk_text_str = " ".join(s.text for s in sentences[start_idx:cur_end])
                final_tokens = self.count_tokens(chunk_text_str)

            # Yedek chunk koruması: overlap yüzünden yeni cümle sığmadıysa overlap'siz yeniden dene
            if start_idx < covered_end and cur_end <= covered_end:
                idx, pending_overlap = covered_end, 0
                continue

            chunks.append(
                TextChunk(
                    chunk_id=len(chunks),
                    text=chunk_text_str,
                    token_count=final_tokens,
                    sentence_start=start_idx,
                    sentence_end=cur_end,
                    sentence_count=cur_end - start_idx,
                    char_start=sentences[start_idx].start,
                    char_end=sentences[cur_end - 1].end,
                    overlap_sentences=pending_overlap,
                    was_hard_split=False,
                    position=round(sentences[start_idx].start / doc_len, 4),
                )
            )
            covered_end = cur_end

            if cur_end >= n_sents:
                break

            idx, pending_overlap = self._compute_next_start(start_idx, cur_end, sent_lens)

        if max_chunks is not None:
            chunks = chunks[:max_chunks]
        return chunks

    def lead(self, text: str) -> Optional[TextChunk]:
        """LEAD modu: yalnızca baştan ilk chunk (cümle sınırında kesilmiş). Boş metinde None."""
        chunks = self.chunk_text(text, max_chunks=1)
        return chunks[0] if chunks else None

    def chunk_batch(self, texts: Sequence[str], max_chunks: Optional[int] = None) -> List[List[TextChunk]]:
        return [self.chunk_text(t, max_chunks=max_chunks) for t in texts]


# -----------------------------------------------------------------------------
# TOKENIZER YÜKLEME + SAHTE TOKENIZER (model indirmeden test)
# -----------------------------------------------------------------------------
class DummyTokenizer:
    """Boşlukla ayrılmış her sözcük için ceil(uzunluk/5) token. YALNIZCA mantık testi içindir."""

    is_fast = False
    eos_token_id = 1

    def __call__(self, text, add_special_tokens: bool = False, truncation: bool = False,
                 padding: bool = False, return_offsets_mapping: bool = False):
        single = isinstance(text, str)
        items = [text] if single else list(text)
        ids = [[7] * sum(-(-len(w) // 5) for w in t.split()) for t in items]
        if add_special_tokens:
            ids = [x + [self.eos_token_id] for x in ids]
        return {"input_ids": ids[0] if single else ids}


def load_tokenizer(name: str):
    if name == "dummy":
        return DummyTokenizer()
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, use_fast=True)


def load_split(data_dir: str, split: str, sample: Optional[int], seed: int) -> pd.DataFrame:
    path = Path(data_dir) / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError(
            f"{path.resolve()} bulunamadı. Çalışma klasörü: {Path.cwd()}. "
            f"--data-dir ile veri klasörünün tam yolunu verin."
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in ("clean_text", "clean_summary"):
        if col not in df.columns:
            raise ValueError(f"{path} içinde '{col}' sütunu yok. Sütunlar: {list(df.columns)}")
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=seed)
    return df.reset_index(drop=True)


# -----------------------------------------------------------------------------
# BİRİM TESTLERİ (EDGE CASES)
# -----------------------------------------------------------------------------
def _sent(k: int) -> str:
    """DummyTokenizer ile tam k token eden, büyük harfle başlayan cümle."""
    return " ".join(["Abcd"] * (k - 1) + ["Abcd."])


def run_self_tests(model_name: str) -> int:
    print("=" * 84)
    print("HAFTA 8: K1 CHUNKER BİRİM TESTLERİ")
    print("=" * 84)

    def texts_of(t: str) -> List[str]:
        return [s.text for s in split_sentences_tr(t)]

    # ---- 1) Cümle bölme -------------------------------------------------------
    sample_tr = (
        "Prof. Dr. Ahmet Yılmaz, T.C. Sağlık Bakanlığı verilerini paylaştı. "
        "29.10.2026 tarihli raporda oran %10.61 olarak açıklandı! "
        "1. sırada yer alan M. Kemal projesi 21. yüzyıl hedeflerine uygundur. "
        "Yıl 2024. Yeni karar A.Ş. yetkililerince duyuruldu..."
    )
    sents = split_sentences_tr(sample_tr)
    assert len(sents) == 5, f"Beklenen 5 cümle, bulunan {len(sents)}: {[s.text for s in sents]}"
    assert sents[0].text.startswith("Prof. Dr. Ahmet Yılmaz")
    assert "%10.61" in sents[1].text
    assert "M. Kemal" in sents[2].text and "21. yüzyıl" in sents[2].text
    assert sents[3].text == "Yıl 2024."
    assert sents[4].text.startswith("Yeni karar")
    for s in sents:
        assert sample_tr[s.start:s.end] == s.text, "Span hizalaması bozuk!"
    print("[OK] Türkçe kısaltma, tarih, ondalık, sıra sayısı ve span hizalama testi geçti.")

    # Birimler ve zayıf kısaltmalar cümle sonunda bölmeli (eski sürümde birleşiyordu)
    assert texts_of("Dolar 35 TL. Euro 38 TL. Altın yükseldi.") == [
        "Dolar 35 TL.", "Euro 38 TL.", "Altın yükseldi."]
    assert texts_of("Ürün 5 kg. Fiyatı yüksek.") == ["Ürün 5 kg.", "Fiyatı yüksek."]
    assert texts_of("Şirket 20 km. Mesafe uzun.") == ["Şirket 20 km.", "Mesafe uzun."]
    assert texts_of("Yangın 2 kat. Bina yıkıldı.") == ["Yangın 2 kat.", "Bina yıkıldı."]
    assert texts_of("Ahmet köy. Yeni gün başladı.") == ["Ahmet köy.", "Yeni gün başladı."]
    # ...ama devam eden cümleyi bölmemeli
    assert texts_of("Bu bir tanım ve vb. diğer şeyler. Sonra gitti.") == [
        "Bu bir tanım ve vb. diğer şeyler.", "Sonra gitti."]
    assert texts_of("Madde No. 5 geçerlidir. Başka madde yok.") == [
        "Madde No. 5 geçerlidir.", "Başka madde yok."]
    assert texts_of("Dr. Ali geldi. Sonra gitti.") == ["Dr. Ali geldi.", "Sonra gitti."]
    assert texts_of("Maç 2. Lig'de oynandı. Skor 1-0.") == ["Maç 2. Lig'de oynandı.", "Skor 1-0."]
    assert texts_of("Bekledi... Sonra gitti.") == ["Bekledi...", "Sonra gitti."]
    assert texts_of("") == [] and texts_of("   ") == []
    print("[OK] Birim/zayıf kısaltma testleri geçti (TL, kg, km, kat, köy, vb., No.).")

    # ---- 2) Mantık testleri (sahte tokenizer, model gerekmez) -----------------
    tok = DummyTokenizer()

    rng = random.Random(0)
    runs = 0
    for _ in range(300):
        text = " ".join(_sent(rng.randint(1, 40)) for _ in range(rng.randint(2, 30)))
        n_sents = len(split_sentences_tr(text))
        for mt in (64, 128):
            for ov in (0, 1, 2):
                chunker = SentenceChunker(tok, max_tokens=mt, overlap_sentences=ov)
                cs = chunker.chunk_text(text)
                runs += 1
                assert cs and cs[-1].sentence_end == n_sents, "metnin sonu kapsanmadı"
                for c in cs:
                    assert c.token_count <= mt, "max_tokens sınırı ihlal edildi!"
                    assert 0.0 <= c.position <= 1.0
                for a, b in zip(cs, cs[1:]):
                    if a.was_hard_split or b.was_hard_split:
                        continue
                    assert b.sentence_end > a.sentence_end, "yedek (yeni cümle getirmeyen) chunk var!"
                    assert b.sentence_start <= a.sentence_end, "kapsanmayan cümle var"
                    assert b.overlap_sentences == a.sentence_end - b.sentence_start <= ov
                    assert text[b.char_start:b.char_end] == b.text
    print(f"[OK] {runs} rastgele kombinasyon: limit, kapsama, ilerleme, yedek chunk yok, overlap sınırı.")

    # Yedek chunk düzeltmesi: B alt kümesi tek başına chunk olmamalı
    abc = _sent(20) + " " + _sent(25) + " " + _sent(40)
    cs = SentenceChunker(tok, max_tokens=64, overlap_sentences=1).chunk_text(abc)
    assert [(c.sentence_start, c.sentence_end, c.overlap_sentences) for c in cs] == [(0, 2, 0), (2, 3, 0)], cs
    # Overlap sığıyorsa korunmalı
    abc = _sent(20) + " " + _sent(15) + " " + _sent(30)
    cs = SentenceChunker(tok, max_tokens=64, overlap_sentences=1).chunk_text(abc)
    assert [(c.sentence_start, c.sentence_end, c.overlap_sentences) for c in cs] == [(0, 2, 0), (1, 3, 1)], cs
    print("[OK] Yedek chunk düzeltmesi: overlap sığmazsa düşüyor, sığarsa korunuyor.")

    # LEAD modu
    text = " ".join(_sent(10) for _ in range(12))  # 120 token
    chunker = SentenceChunker(tok, max_tokens=41, overlap_sentences=1)  # kullanılabilir 40 -> 4 cümle
    full = chunker.chunk_text(text)
    assert len(full) > 2
    assert [c.text for c in chunker.chunk_text(text, max_chunks=1)] == [full[0].text]
    assert [c.text for c in chunker.chunk_text(text, max_chunks=2)] == [c.text for c in full[:2]]
    assert chunker.lead(text).text == full[0].text and chunker.lead("") is None
    short = _sent(5)
    assert chunker.lead(short).text == short and len(chunker.chunk_text(short, max_chunks=1)) == 1
    print("[OK] Lead modu: max_chunks=1 tam modun ilk chunk'ı; kısa metin bütün olarak dönüyor.")

    # Hard-split: virgülsüz ve virgüllü aşırı uzun cümle
    chunker = SentenceChunker(tok, max_tokens=64, overlap_sentences=1)
    no_punct = " ".join(["abcd"] * 300) + " sonu."
    cs = chunker.chunk_text("Uzun " + no_punct)
    assert len(cs) > 2 and all(c.token_count <= 64 and c.was_hard_split for c in cs)
    clauses = "Uzun cümle, " + ", ".join(" ".join(["abcd"] * 12) for _ in range(20)) + " bitti."
    cs = chunker.chunk_text(clauses)
    assert len(cs) > 2 and all(c.token_count <= 64 and c.was_hard_split for c in cs)
    giant = "Başla " + "a" * 500 + " bitti."
    cs = chunker.chunk_text(giant)
    assert all(c.token_count <= 64 for c in cs) and any(c.was_hard_split for c in cs)
    print("[OK] Hard-split: virgülsüz, virgüllü ve dev kelime durumlarında limit korunuyor.")

    assert chunker.chunk_text("") == [] and chunker.chunk_text("   ") == []
    print("[OK] Boş girdi testi geçti.")

    # ---- 3) Gerçek tokenizer testleri -----------------------------------------
    if model_name == "dummy":
        print("\n[ATLANDI] Gerçek tokenizer testleri (--model dummy).")
        print("\nModel gerektirmeyen tüm testler başarıyla tamamlandı.")
        return 0

    try:
        tokenizer = load_tokenizer(model_name)
    except Exception as exc:  # ağ/model hatası
        print(f"\n[HATA] Tokenizer yüklenemedi ({model_name}): {exc}")
        return 1
    chunker = SentenceChunker(tokenizer, max_tokens=64, overlap_sentences=1)

    short_chunks = chunker.chunk_text("Kısa bir Türkçe haber cümlesi.")
    assert len(short_chunks) == 1 and short_chunks[0].token_count <= 64
    print("[OK] Kısa metin (fast path) testi geçti.")

    long_news = " ".join(
        f"Haberin {i}. cümlesinde ekonomik göstergeler ve enflasyon beklentileri değerlendirildi."
        for i in range(1, 25)
    )
    chunks = chunker.chunk_text(long_news)
    assert len(chunks) > 2, "Uzun metin birden fazla parçaya bölünmeliydi."
    assert all(c.token_count <= 64 for c in chunks), "max_tokens sınırı ihlal edildi!"
    assert any(c.overlap_sentences == 1 for c in chunks[1:]), "Overlap uygulanmadı!"
    assert len(chunker.chunk_text(long_news, max_chunks=1)) == 1
    print(f"[OK] Uzun metin + overlap + lead testi geçti ({len(chunks)} parça, "
          f"maks {max(c.token_count for c in chunks)} token).")

    no_punct = " ".join(["ekonomi", "enflasyon", "merkez", "bankası", "faiz", "kararı"] * 40)
    hard_chunks = chunker.chunk_text(no_punct)
    assert len(hard_chunks) > 2
    assert all(c.token_count <= 64 for c in hard_chunks), "Hard-split max_tokens sınırını aştı!"
    assert all(c.was_hard_split for c in hard_chunks), "Hard-split bayrağı işaretlenmedi!"
    print(f"[OK] Noktasız tek cümle (hard-split) testi geçti ({len(hard_chunks)} parça, "
          f"maks {max(c.token_count for c in hard_chunks)} token).")

    print("\nTüm birim testleri başarıyla tamamlandı.")
    return 0


# -----------------------------------------------------------------------------
# DEMO
# -----------------------------------------------------------------------------
def run_demo(args: argparse.Namespace) -> None:
    tokenizer = load_tokenizer(args.model)
    chunker = SentenceChunker(tokenizer, args.max_tokens, args.overlap_sentences, args.source_prefix)
    df = load_split(args.data_dir, args.splits[0], None, args.seed)
    text = df.loc[args.demo, "clean_text"]
    chunks = chunker.chunk_text(text, max_chunks=args.max_chunks)
    total = chunker.count_tokens(text.strip())
    print(f"Doküman #{args.demo} ({args.splits[0]}): {len(text):,} karakter, toplam {total:,} token | "
          f"limit {args.max_tokens} | {len(chunks)} chunk")
    for c in chunks:
        print(f"\n--- chunk {c.chunk_id} | cümle {c.sentence_start}-{c.sentence_end} | {c.token_count} token | "
              f"konum {c.position:.2f} | overlap {c.overlap_sentences} | hard_split {c.was_hard_split}")
        print(f"    başı : {c.text[:120]}")
        print(f"    sonu : {c.text[-120:]}")


# -----------------------------------------------------------------------------
# TR-NEWS DOĞRULAMA & RAPORLAMA ANALİZİ
# -----------------------------------------------------------------------------
def check_pair_budget(args: argparse.Namespace, tokenizer) -> None:
    """NLI için: [CLS] pasaj [SEP] özet_cümlesi [SEP] çifti pencereye sığıyor mu?"""
    df = load_split(args.data_dir, args.splits[0], min(args.sample or 3000, 3000), args.seed)
    lens: List[int] = []
    for summ in df["clean_summary"]:
        sents = [s.text for s in split_sentences_tr(summ.strip())]
        if sents:
            enc = tokenizer(sents, add_special_tokens=False, truncation=False, padding=False)
            lens.extend(len(ids) for ids in enc["input_ids"])
    arr = np.asarray(lens)
    room = args.pair_limit - args.max_tokens - args.pair_specials
    print("\n" + "-" * 84)
    print(f"NLI ÇİFT BÜTÇESİ (pencere {args.pair_limit}, pasaj {args.max_tokens}, özel token {args.pair_specials})")
    print("-" * 84)
    print(f"Özet cümlesine kalan yer : {room} token")
    print(f"Özet cümlesi token (p50/p95/p99/maks): "
          f"{int(np.percentile(arr, 50))} / {int(np.percentile(arr, 95))} / "
          f"{int(np.percentile(arr, 99))} / {int(arr.max())}  ({len(arr):,} cümle)")
    print(f"Yere sığan özet cümlesi  : %{(arr <= room).mean() * 100:.2f}   "
          f"({'YETERLİ' if room >= np.percentile(arr, 99) else 'YETERSİZ: max_tokens düşürülmeli'})")
    print("(Sayımlar yalnızca --model ile verilen tokenizer içindir; K4'ün NLI tokenizer'ı ile çalıştırın.)")


def analyze_splits(args: argparse.Namespace) -> None:
    print("=" * 84)
    print("HAFTA 8: K1 CHUNKING DOĞRULAMA VE İSTATİSTİK ANALİZİ")
    print("=" * 84)
    print(f"Model/tokenizer   : {args.model}")
    print(f"max_tokens        : {args.max_tokens}")
    print(f"overlap_sentences : {args.overlap_sentences}")
    print(f"source_prefix     : {args.source_prefix!r}")

    tokenizer = load_tokenizer(args.model)
    chunker = SentenceChunker(
        tokenizer=tokenizer,
        max_tokens=args.max_tokens,
        overlap_sentences=args.overlap_sentences,
        source_prefix=args.source_prefix,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model.strip("/\\").split("/")[-1])

    summary_rows: List[Dict[str, object]] = []
    example_rows: List[Dict[str, object]] = []

    for split in args.splits:
        df = load_split(args.data_dir, split, args.sample, args.seed)
        texts = df["clean_text"].tolist()
        t0 = time.time()

        chunk_counts: List[int] = []
        chunk_tokens_multi: List[int] = []
        violations = 0
        hard_split_docs = 0
        hard_split_chunks = 0
        redundant_chunks = 0
        total_chunks = 0
        example_docs = 0

        for doc_idx, text in enumerate(texts):
            chunks = chunker.chunk_text(text)
            n_ch = len(chunks)
            chunk_counts.append(n_ch)
            total_chunks += n_ch

            doc_hard = False
            for c in chunks:
                if c.token_count > args.max_tokens:
                    violations += 1
                if c.was_hard_split:
                    hard_split_chunks += 1
                    doc_hard = True
                if n_ch > 1:
                    chunk_tokens_multi.append(c.token_count)
            for a, b in zip(chunks, chunks[1:]):
                if not (a.was_hard_split or b.was_hard_split) and b.sentence_end <= a.sentence_end:
                    redundant_chunks += 1
            if doc_hard:
                hard_split_docs += 1

            # Rapor için ilk 5 parçalanmış dokümanı kaydet (sadece ilk split'ten)
            if n_ch >= 2 and example_docs < 5 and split == args.splits[0]:
                example_docs += 1
                for c in chunks:
                    row = asdict(c)
                    row["split"] = split
                    row["doc_idx"] = doc_idx
                    row["text_preview"] = c.text[:140].replace("\n", " ")
                    del row["text"]
                    example_rows.append(row)

        elapsed = time.time() - t0
        arr = np.asarray(chunk_counts, dtype=np.int64)
        multi = arr[arr > 1]
        multi_pct = (len(multi) / max(len(arr), 1)) * 100
        avg_fill_multi = (
            (float(np.mean(chunk_tokens_multi)) / args.max_tokens * 100)
            if chunk_tokens_multi
            else 0.0
        )

        row = {
            "split": split,
            "docs": len(arr),
            "single_chunk_docs": int((arr == 1).sum()),
            "multi_chunk_docs": int(len(multi)),
            "multi_chunk_pct": round(multi_pct, 2),
            "total_chunks": total_chunks,
            "avg_chunks_all": round(float(arr.mean()), 3),
            "avg_chunks_multi": round(float(multi.mean()), 2) if len(multi) else 0.0,
            "p95_chunks_multi": int(np.percentile(multi, 95)) if len(multi) else 0,
            "max_chunks": int(arr.max()) if len(arr) else 0,
            "avg_fill_pct_multi": round(avg_fill_multi, 2),
            "hard_split_docs": hard_split_docs,
            "hard_split_chunks": hard_split_chunks,
            "redundant_chunks": redundant_chunks,
            "limit_violations": violations,
            "docs_per_sec": round(len(arr) / max(elapsed, 1e-6), 1),
        }
        summary_rows.append(row)

        print("\n" + "-" * 84)
        print(f"SPLIT: {split} ({len(arr):,} doküman | {elapsed:.1f} sn | {row['docs_per_sec']} dok/sn)")
        print("-" * 84)
        ref_note = (
            "   [Hafta 7 kapsama @1024, train: %89,39]"
            if args.max_tokens == 1024 and args.model == DEFAULT_MODEL
            else ""
        )
        print(f"Tek parçada sığan doküman : {row['single_chunk_docs']:,} (%{100 - multi_pct:.2f}){ref_note}")
        print(f"Parçalanan doküman (>1)   : {row['multi_chunk_docs']:,} (%{multi_pct:.2f})")
        print(f"Parçalananlarda ort/p95/mx: {row['avg_chunks_multi']} / {row['p95_chunks_multi']} / {row['max_chunks']} parça")
        print(f"Parçalananlarda doluluk   : %{row['avg_fill_pct_multi']} (ort. token / {args.max_tokens})")
        print(f"Hard-split gereken doküman: {hard_split_docs:,} ({hard_split_chunks:,} parça)")
        print(f"Yedek (yeni cümlesiz) chunk: {redundant_chunks}  ({'BAŞARILI' if redundant_chunks == 0 else 'KONTROL EDİN!'})")
        print(f"max_tokens ihlali         : {violations}  ({'BAŞARILI' if violations == 0 else 'HATA!'})")

    summary_path = out_dir / f"chunking_ozet_{slug}_{args.max_tokens}.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    if example_rows:
        ex_path = out_dir / f"chunking_ornekler_{slug}_{args.max_tokens}.csv"
        pd.DataFrame(example_rows).to_csv(ex_path, index=False, encoding="utf-8-sig")

    if args.pair_limit:
        check_pair_budget(args, tokenizer)
    print(f"\nCSV çıktıları kaydedildi: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# LEAD-BIAS ANALİZİ + KUYRUK GÜRÜLTÜSÜ
# -----------------------------------------------------------------------------
TAIL_PATTERNS: Dict[str, str] = {
    "kaynak:": r"kaynak\s*:",
    "editör/muhabir": r"editör|muhabir|haber merkezi",
    "paylaş/abone/takip": r"paylaş|abone ol|takip et|tıkla|devamı için|ilgili haber",
    "telif": r"©|copyright|tüm hakları|her hakkı saklı",
    "ajans imzası": r"\((?:aa|iha|ıha|dha|ap|afp|reuters)\)",
    "fotoğraf künyesi": r"foto(?:ğraf)?\s*:",
}
WORD_RE = re.compile(r"\w+")


def analyze_lead_bias(args: argparse.Namespace) -> None:
    print("=" * 84)
    print("HAFTA 8: K1 LEAD-BIAS ANALİZİ VE KUYRUK GÜRÜLTÜSÜ")
    print("=" * 84)
    tokenizer = load_tokenizer(args.model)
    L = args.max_tokens
    budgets = sorted(set(args.budgets) | {L})
    chunkers = {
        b: SentenceChunker(tokenizer, b, overlap_sentences=0, source_prefix=args.source_prefix)
        for b in budgets
    }
    split = args.bias_split
    df = load_split(args.data_dir, split, args.bias_sample, args.seed)
    print(f"Model: {args.model} | split: {split} | {len(df):,} doküman | limitler: {budgets}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model.strip("/\\").split("/")[-1])

    tail_re = {k: re.compile(p) for k, p in TAIL_PATTERNS.items()}
    tail_hits = {k: [0, 0] for k in TAIL_PATTERNS}  # [son, baş] doküman sayısı
    hist_all = np.zeros(10)
    hist_long = np.zeros(10)
    rows: List[Dict[str, float]] = []
    skipped = 0
    t0 = time.time()

    for n_done, (text, summ) in enumerate(zip(df["clean_text"], df["clean_summary"]), 1):
        if n_done % 2000 == 0:
            print(f"  ...{n_done:,}/{len(df):,} ({time.time() - t0:.0f} sn)")
        cleaned = text.strip()
        lowered = _tr_lower(cleaned)
        S = {w for w in WORD_RE.findall(_tr_lower(summ)) if len(w) >= args.min_word_len}
        if not cleaned or len(lowered) != len(cleaned) or not S:
            skipped += 1
            continue

        # Kuyruk / baş gürültüsü
        tail, head = lowered[-args.tail_chars:], lowered[:args.tail_chars]
        for k, rx in tail_re.items():
            tail_hits[k][0] += bool(rx.search(tail))
            tail_hits[k][1] += bool(rx.search(head))

        # Özet kelimelerinin kaynaktaki ilk geçiş konumu
        first_end: Dict[str, int] = {}
        first_start: Dict[str, int] = {}
        for m in WORD_RE.finditer(lowered):
            w = m.group()
            if w in S and w not in first_end:
                first_start[w], first_end[w] = m.start(), m.end()
                if len(first_end) == len(S):
                    break

        total_tok = chunkers[L].count_tokens(cleaned)
        row: Dict[str, float] = {"s_n": len(S), "full_hits": len(first_end), "total_tokens": total_tok}
        for b in budgets:
            lead = chunkers[b].lead(cleaned)
            row[f"hits_{b}"] = sum(1 for e in first_end.values() if e <= lead.char_end)
            row[f"long_{b}"] = int(total_tok > b)
        rows.append(row)

        is_long = total_tok > L
        for pos in first_start.values():
            bin_ = min(int(pos / len(lowered) * 10), 9)
            hist_all[bin_] += 1
            if is_long:
                hist_long[bin_] += 1

    d = pd.DataFrame(rows)
    print(f"\nAnaliz edilen: {len(d):,} doküman (atlanan: {skipped:,})")

    print("\n" + "=" * 84)
    print(f"A) LEAD-BIAS: referans özetin kelimeleri (>= {args.min_word_len} harf, tekil) kaynağın baş kısmında")
    print("   (cümle sınırında kesilmiş ilk chunk) ne kadar bulunuyor?")
    print("=" * 84)
    print("recall = özet kelimelerinin lead'de bulunan oranı (küme tabanlı ROUGE-1 recall benzeri)")
    print("pay    = lead'de bulunan / tam metinde bulunabilen özet kelimeleri (1.00 = hiçbiri kaybolmuyor)")
    print("'uzun' = o limite sığmayan dokümanlar (varsayımın asıl sınandığı grup)\n")
    print(f"{'limit':>6}{'grup':>8}{'doküman':>10}{'lead recall':>13}{'tam recall':>12}{'pay':>8}")
    lead_rows = []
    for b in budgets:
        for name, sub in (("tümü", d), ("uzun", d[d[f"long_{b}"] == 1])):
            if len(sub) == 0:
                continue
            rec_lead = float((sub[f"hits_{b}"] / sub["s_n"]).mean())
            rec_full = float((sub["full_hits"] / sub["s_n"]).mean())
            share = float(sub[f"hits_{b}"].sum() / max(sub["full_hits"].sum(), 1))
            print(f"{b:>6}{name:>8}{len(sub):>10,}{rec_lead:>13.3f}{rec_full:>12.3f}{share:>8.3f}")
            lead_rows.append({"limit": b, "group": name, "docs": len(sub), "lead_recall": rec_lead,
                              "full_recall": rec_full, "lead_share_of_findable": share})
    pd.DataFrame(lead_rows).to_csv(out_dir / f"lead_bias_{slug}.csv", index=False, encoding="utf-8-sig")

    print("\nÖzet kelimelerinin kaynaktaki İLK geçiş konumu (metnin %10'luk dilimleri, %):")
    hist_rows = []
    for name, h in (("tümü", hist_all), ("uzun", hist_long)):
        tot = h.sum()
        if tot == 0:
            continue
        shares = h / tot * 100
        print(f"  {name:<5}: " + " ".join(f"{s:5.1f}" for s in shares))
        hist_rows.append({"group": name, **{f"bin_{i * 10}_{i * 10 + 10}": float(s) for i, s in enumerate(shares)}})
    print("         " + " ".join(f"{i * 10:>2}-{i * 10 + 10:<2}" for i in range(10)))
    pd.DataFrame(hist_rows).to_csv(out_dir / f"lead_bias_pozisyon_{slug}.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 84)
    print(f"B) KUYRUK GÜRÜLTÜSÜ (son/ilk {args.tail_chars} karakterde kalıp içeren doküman %)")
    print("=" * 84)
    print(f"{'kalıp':<22}{'son':>8}{'baş':>8}")
    tail_rows = []
    n_docs = max(len(d), 1)
    for k, (t, h) in tail_hits.items():
        print(f"{k:<22}{t / n_docs * 100:>7.2f}%{h / n_docs * 100:>7.2f}%")
        tail_rows.append({"pattern": k, "tail_docs_pct": t / n_docs * 100, "head_docs_pct": h / n_docs * 100})
    pd.DataFrame(tail_rows).to_csv(out_dir / f"tail_gurultu_{slug}.csv", index=False, encoding="utf-8-sig")
    print("(Son >> baş ise kalıp gerçekten kuyruk gürültüsüdür; cleaning.py'ye ek adım olarak düşünülebilir.)")
    print(f"\nCSV çıktıları: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Hafta 8 K1: Cümle tabanlı chunking modülü")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="'dummy' = tokenizer indirmeden mantık denemesi")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="eda_sonuclari")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=list(SPLIT_FILES))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--overlap-sentences", type=int, default=1)
    parser.add_argument("--source-prefix", default="")
    parser.add_argument("--sample", type=int, default=None, help="Hızlı deneme için rastgele N doküman")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true", help="Birim testlerini çalıştır")
    parser.add_argument("--analyze", action="store_true", help="Chunk istatistikleri (--splits üzerinde)")
    parser.add_argument("--lead-bias", action="store_true", help="Lead-bias analizi + kuyruk gürültüsü")
    parser.add_argument("--demo", type=int, default=None, metavar="INDEKS",
                        help="--splits'in ilk split'inden bir dokümanın chunk'larını göster")
    parser.add_argument("--max-chunks", type=int, default=None, help="--demo için: 1 = lead modu")
    parser.add_argument("--pair-limit", type=int, default=None,
                        help="NLI çift penceresi (örn. 512): özet cümlesine yer kalıyor mu kontrol eder")
    parser.add_argument("--pair-specials", type=int, default=3, help="Çift girdideki özel token sayısı (CLS+SEP+SEP)")
    parser.add_argument("--bias-split", default="train", choices=list(SPLIT_FILES))
    parser.add_argument("--bias-sample", type=int, default=10000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 768, 1024])
    parser.add_argument("--min-word-len", type=int, default=3, help="Lead-bias'ta sayılan en kısa kelime")
    parser.add_argument("--tail-chars", type=int, default=150)
    args = parser.parse_args()

    if not (args.self_test or args.analyze or args.lead_bias or args.demo is not None):
        # Argümansız çalıştırılırsa önce birim testlerini çalıştır
        return run_self_tests(args.model)

    code = 0
    if args.self_test:
        code = run_self_tests(args.model)
    if args.demo is not None:
        run_demo(args)
    if args.analyze:
        analyze_splits(args)
    if args.lead_bias:
        analyze_lead_bias(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
