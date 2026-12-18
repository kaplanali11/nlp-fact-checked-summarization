"""Türkçeye duyarlı küçük metin yardımcıları."""
from __future__ import annotations

import re
from typing import Set

# Python'da "İ".lower() -> "i̇" (birleştirici noktalı) ve "I".lower() -> "i" olur;
# Türkçede doğrusu "i" ve "ı". Önce elle eşliyoruz.
_TR_MAP = str.maketrans({"İ": "i", "I": "ı"})
# Sadece sözcük örtüşmesi (retrieval) için: aksanları sil. K3'ün inference.py
# öz-testi gibi ASCII'ye çevrilmiş metinler ("Universitesi", "arastirma") ile
# aksanlı metinler aynı kök olarak eşleşsin.
_FOLD = str.maketrans("çğışöüâîû", "cgisouaiu")
_WORD = re.compile(r"\w+", re.UNICODE)
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
# T5/mT5 çıktısında sızabilen sentinel / özel token artıkları
_SPECIAL = re.compile(r"<extra_id_\d+>|<pad>|</s>|<unk>")


def tr_lower(text: str) -> str:
    return text.translate(_TR_MAP).lower()


def fold_diacritics(text: str) -> str:
    return tr_lower(text).translate(_FOLD)


def content_stems(text: str, stem_len: int = 5, min_len: int = 3) -> Set[str]:
    """Kaba 'stemmer': Türkçe sondan eklemeli olduğu için ilk `stem_len` karakteri al.

    Sadece pencere sıralamasında (retrieval) kullanılır, NLI kararını etkilemez.
    Kısa/ek benzeri token'lar (<min_len) atılır; aksanlar silinir.
    """
    return {t[:stem_len] for t in _WORD.findall(fold_diacritics(text)) if len(t) >= min_len}


def extract_numbers(text: str) -> Set[str]:
    """Metindeki sayıları ayraçlardan arındırılmış rakam dizisi olarak döndürür.

    "1.500" ve "1,500" -> "1500". Ondalıklarda ("3,5" -> "35") çakışma olabilir;
    bu kasıtlı olarak toleranslı (false-positive yerine false-negative tercih edildi).
    """
    return {re.sub(r"[.,]", "", m) for m in _NUM.findall(text)}


def clean_summary(text: str) -> str:
    """K3'ün ürettiği özetten sentinel token artıklarını temizler, boşlukları toplar."""
    text = re.sub(r"\s+", " ", _SPECIAL.sub(" ", text or "")).strip()
    # K3 çıktısındaki detokenizasyon artığı: "Üniversitesi , Tınaztepe ... duyurdu ."
    return re.sub(r"\s+([,.;:!?…])", r"\1", text)


# --------------------------------------------------------------- varlık koruması
# NLI modelleri "Esenler" yerine "Kocaeli" gibi kaynakta HİÇ geçmeyen özel isimleri
# sık kaçırıyor (yüksek entailment veriyor). Özetteki özel isim adayları kaynakta
# (kesme işaretinden önceki kök, Türkçe eklere toleranslı önek eşleşmesiyle) aranır.
_TOK = re.compile(r"[\w’']+", re.UNICODE)
_APOS = re.compile(r"[’']")
_QSTART = re.compile(r"(``|[\"“‘(:])\s*$")


def _ent_base(token: str) -> str:
    return fold_diacritics(_APOS.split(token)[0])


def extract_entities(text: str) -> Set[str]:
    """Özel isim adayları (aksansız, küçük harf, kesme işaretinden önceki kök).

    Büyük harfle başlayan sözcükler alınır. Cümle başındaki (veya alıntı/iki nokta
    sonrasındaki) sözcük yalnızca kesme işareti taşıyorsa ("Kocaeli’nin") ya da
    tamamı büyük harfse ("ATV") alınır; aksi halde sıradan bir sözcük olabilir.
    """
    out: Set[str] = set()
    for i, m in enumerate(_TOK.finditer(text or "")):
        tok = m.group(0)
        core = _APOS.split(tok)[0]
        if len(core) < 2 or core.isdigit() or not core[0].isupper():
            continue
        starts = i == 0 or bool(_QSTART.search(text[:m.start()]))
        if starts and not (_APOS.search(tok) or core.isupper()):
            continue
        out.add(_ent_base(tok))
    return out


def _lcp(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _required_prefix(e: str) -> int:
    # Eklere tolerans: kısa isimde tam eşleşme, uzunda ilk 4-6 harf yeterli.
    return min(len(e), max(4, min(6, len(e) - 2)))


# Para birimi kısaltmaları özel isim sayılmaz: özet "5 bin 375 TL", kaynak "5 bin 375 lira" diyebilir.
_CURRENCY = {"tl", "ytl", "try", "lira", "usd", "eur", "euro", "dolar"}


def _tok_in(t: str, bases) -> bool:
    # 3 harf ve altı (kısaltmalar: AB, BM, TC) tam eşleşmeli: "ab" ile "abd" eşleşmesin.
    need = len(t) if len(t) <= 3 else _required_prefix(t)
    return any(_lcp(s, t) >= need and (len(t) > 3 or s == t) for s in bases)


def _alias_groups():
    from .aliases import ALIAS_GROUPS
    return [[tuple(_ent_base(w) for w in _TOK.findall(p)) for p in g] for g in ALIAS_GROUPS]


_ALIASES = None


def alias_excused(source_bases: Set[str]) -> Set[str]:
    """Kaynakta herhangi bir yazılışı geçen eşdeğer-ad gruplarının tüm sözcükleri."""
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = _alias_groups()
    out: Set[str] = set()
    for group in _ALIASES:
        if any(all(_tok_in(t, source_bases) for t in phrase) for phrase in group):
            out.update(t for phrase in group for t in phrase)
    return out


def missing_entities(hypothesis: str, source: str, use_aliases: bool = True) -> Set[str]:
    """Özetteki, kaynakta karşılığı olmayan özel isim adayları.

    use_aliases: kaynakta "MHP" geçiyorsa özetteki "Milliyetçi Hareket Partisi" gibi
    eşdeğer yazılışlar eksik sayılmaz (bkz. aliases.py).
    """
    src = {_ent_base(t) for t in _TOK.findall(source or "")}
    excused = alias_excused(src) if use_aliases else set()
    return {e for e in extract_entities(hypothesis) if e not in _CURRENCY
            and not any(_lcp(s, e) >= _required_prefix(e) for s in src)
            and not any(_lcp(x, e) >= _required_prefix(e) for x in excused)}


# --------------------------------------------------------- olumsuzluk koruması
# Hafta 12 soyut stres testi: NLI "sigarayı bırakMAMAyı kolaylaştıracak" cümlesine, kanıt
# "bırakmayı" derken e=0.96 verdi. Türkçede olumsuzluk fiil içi -mA- ekiyle yapıldığı için
# sözcük örtüşmesi neredeyse tam kalıyor. Kural: özetteki olumsuz fiil (kök + mA + olumsuz ek)
# kaynakta hiç geçmiyor ama kanıtta aynı kökün olumlusu geçiyorsa (veya tersi) -> uyumsuzluk.
_W = re.compile(r"\w+", re.UNICODE)
_MA = re.compile(r"m[ae]")
# -mA'dan sonra gelip olumsuzluğu belirleyen ekler (geçmiş, geniş, gelecek, sıfat-fiil, zarf-fiil...)
_NEG_REST = re.compile(r"^(d[ıiuü]|z|m[ıiuü]ş|y[ae]c[ae]k|y[ae]n|y[ıiuü]p|d[ae]n|s[ıiuü]n(l[ae]r)?$|m[ae]|y[ıiuü]n|yor|d[ıiuü]ğ|ks[ıiuü]z)")


def _neg_split(tok: str):
    """tok = kök + mA + olumsuz-ek ise (kök, ek); değilse None."""
    for m in _MA.finditer(tok, 3):
        i = m.start()
        if _NEG_REST.match(tok[i + 2:]):
            return tok[:i], tok[i + 2:]
    return None


def _neg_hits(h_toks, p_toks, src_toks):
    from difflib import SequenceMatcher
    hits = []
    for t in h_toks:
        if t in src_toks:
            continue
        sp = _neg_split(t)
        if not sp or len(sp[0]) < 3:
            continue
        stem, rest = sp
        noun = t[:len(stem) + 2]  # "anlaşma"+"dan": -mA ile türemiş ad, olumsuzluk değil
        if not _MA.match(rest) and (noun in src_toks or noun in h_toks or noun in p_toks):
            continue
        pos = stem + rest
        for p in p_toks:
            if p.startswith(stem) and not _neg_split(p) and SequenceMatcher(None, pos, p).ratio() >= 0.8:
                hits.append((t, p))
                break
    return hits


def negation_mismatch(hypothesis: str, evidence: str, source: str = "") -> list:
    """[(özetteki sözcük, kanıttaki karşılığı), ...]; boşsa uyumsuzluk yok."""
    h = _W.findall(tr_lower(hypothesis or ""))
    p = _W.findall(tr_lower(evidence or ""))
    src = set(_W.findall(tr_lower(source))) if source else set(p)
    return _neg_hits(h, p, src) + [(b, a) for a, b in _neg_hits(p, h, set(h))]
