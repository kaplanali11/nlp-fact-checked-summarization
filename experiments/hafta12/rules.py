"""Aday kural iyileştirmeleri (K4 guardrail)."""
import re, sys
from difflib import SequenceMatcher
sys.path.insert(0, "/home/claude/sm")
from src.guardrail.text_utils import extract_numbers, extract_entities, _TOK, _ent_base, _lcp, _required_prefix, tr_lower

# ---- para birimi eşdeğerleri: "TL" özel isim sayılmasın (kaynakta "lira" yazabilir)
_CURRENCY = {"tl", "ytl", "try", "lira", "usd", "eur", "euro", "dolar"}

def missing_entities2(hyp, scope):
    src = {_ent_base(t) for t in _TOK.findall(scope or "")}
    return {e for e in extract_entities(hyp) if e not in _CURRENCY
            and not any(_lcp(s, e) >= _required_prefix(e) for s in src)}

# ---- olumsuzluk uyumsuzluğu
_W = re.compile(r"\w+", re.UNICODE)
_NEG_WORDS = {"değil", "yok", "hiç", "asla"}
_NEG_INFIX = re.compile(r"m[ae]")

def _toks(t): return [w for w in _W.findall(tr_lower(t))]

def _sim(a, b): return SequenceMatcher(None, a, b).ratio()

_NEG_REST = re.compile(r"^(d[ıiuü]|z|m[ıiuü]ş|y[ae]c[ae]k|y[ae]n|y[ıiuü]p|d[ae]n|s[ıiuü]n(l[ae]r)?$|m[ae]|y[ıiuü]n|yor|d[ıiuü]ğ|ks[ıiuü]z)")

def _neg_split(t):
    """t = kök + mA + olumsuz-ek ise (kök, ek) döndür; değilse None."""
    for m in _NEG_INFIX.finditer(t, 3):
        i = m.start()
        if i >= 3 and _NEG_REST.match(t[i + 2:]):
            return t[:i], t[i + 2:]
    return None

def _neg_pairs(h_toks, p_toks, src_toks):
    """h'de olumsuz fiil (kök+mA+ek), kaynakta hiç geçmiyor; kanıtta aynı fiilin olumlusu var."""
    hits = []
    for t in h_toks:
        if t in src_toks: continue
        sp = _neg_split(t)
        if not sp: continue
        stem, rest = sp
        if len(stem) < 3: continue
        noun = t[:len(stem) + 2]          # "anlaşma"+"dan": -mA ile türemiş ad, olumsuzluk değil
        if not _NEG_INFIX.match(rest) and (noun in src_toks or noun in h_toks or noun in p_toks): continue
        pos = stem + rest
        for p in p_toks:
            if p.startswith(stem) and not _neg_split(p) and _sim(pos, p) >= 0.8:
                hits.append((t, p)); break
    return hits

def negation_mismatch(hyp, ev, src=None):
    h, p = _toks(hyp), _toks(ev); s = set(_toks(src)) if src else set(p)
    return _neg_pairs(h, p, s) + [(b, a) for a, b in _neg_pairs(p, h, set(h))]
