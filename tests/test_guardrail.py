"""K4 birim testleri. Gerçek model indirmez; sahte NLI backend ve sahte K3 kullanır."""
import json

from src.guardrail import (
    FactCheckNLI,
    GuardrailConfig,
    GuardrailVerifier,
    Verdict,
    split_and_match,
    split_sentences,
    summarize_and_verify,
)
from src.guardrail.berturk_nli import NLIBackend
from src.guardrail.sentence_matcher import build_windows
from src.guardrail.text_utils import clean_summary, content_stems, tr_lower


class KeywordBackend(NLIBackend):
    """Sözcük örtüşmesine bakan sahte NLI; karar mantığını test etmek için yeterli."""

    def __init__(self):
        self.calls = 0

    def predict_proba(self, pairs):
        self.calls += 1
        out = []
        for premise, hyp in pairs:
            hs, ps = content_stems(hyp), content_stems(premise)
            ratio = len(hs & ps) / len(hs) if hs else 0.0
            if "değil" in tr_lower(hyp) and "değil" not in tr_lower(premise) and ratio > 0.6:
                out.append((0.05, 0.1, 0.85))
            elif ratio >= 0.8:
                out.append((0.9, 0.08, 0.02))
            else:
                out.append((0.1, 0.8, 0.1))
        return out


def make(**kw):
    return GuardrailVerifier(GuardrailConfig(**kw), backend=KeywordBackend())


# K1'in data/samples.json içindeki gerçek örnek
SAMPLE = (
    "Dokuz Eylül Üniversitesi Rektörlüğü, Tınaztepe Yerleşkesi bünyesinde ileri teknoloji "
    "ve yapay zeka araştırma merkezinin temellerinin atıldığını duyurdu. Merkezin inşaatının "
    "önümüzdeki ay başlayacağı ve 2027 yılı sonunda tamamlanacağı bildirildi. Açılış "
    "protokolüne yalnızca mühendislik fakültesi öğretim üyeleri davet edildi."
)


# ---------------------------------------------------------------- splitter
def test_splitter_abbreviation_and_ordinal():
    s = split_sentences("Dr. Ahmet Yılmaz 5. kata çıktı. Sonra indi.")
    assert s == ["Dr. Ahmet Yılmaz 5. kata çıktı.", "Sonra indi."]


def test_splitter_decimal_and_date():
    assert len(split_sentences("Fiyat 3.5 lira oldu. Herkes şaşırdı!")) == 2
    assert len(split_sentences("Toplantı 11.11.2026 tarihinde yapıldı. Başkan konuştu.")) == 2


def test_splitter_initial_and_empty():
    assert len(split_sentences("M. Kemal geldi. Herkes alkışladı.")) == 2
    assert split_sentences("   ") == []


def test_splitter_no_final_period():
    # mT5 özetleri sık sık noktasız biter
    assert split_sentences("Merkez 2027'de açılacak") == ["Merkez 2027'de açılacak"]


def test_windows_cover_tail():
    sents = [f"Cümle {i}." for i in range(7)]
    assert build_windows(sents, size=3, stride=2)[-1].endswith("Cümle 6.")


def test_split_and_match_contract():
    m = split_and_match(SAMPLE, "Merkez 2027 sonunda bitecek. Davet kısıtlı.", window_size=2, top_k=1)
    assert [x["index"] for x in m] == [0, 1]
    assert all(len(x["premises"]) == 1 for x in m)
    assert split_and_match("", "Bir cümle.") == []
    assert split_and_match(SAMPLE, "") == []


# ------------------------------------------------------- K3 çıktısı uyumu
def test_clean_summary_strips_sentinels():
    assert clean_summary("<extra_id_0> Merkez  açıldı. </s><pad>") == "Merkez açıldı."


def test_ascii_folded_text_still_retrieves_and_entails():
    # K3'ün inference.py öz-testi ASCII'ye çevrilmiş Türkçe kullanıyor
    src = "Başkent Ankara'dır. Nüfusu fazladır. Hava soğuktur."
    r = make().verify(src, "Baskent Ankara'dir.")
    assert r.results[0].verdict == Verdict.ENTAILMENT


# ---------------------------------------------------------------- verifier
SRC = "Ankara Türkiye'nin başkentidir. Nüfusu beş milyonu aşıyor."


def test_entailed_is_green():
    r = make().verify(SRC, "Ankara Türkiye'nin başkentidir.")
    assert r.results[0].verdict == Verdict.ENTAILMENT
    assert r.results[0].ui_color == "green"
    assert r.faithfulness_score == 1.0


def test_unsupported_is_red_neutral():
    r = make().verify(SRC, "Ankara dünyanın en büyük şehridir.")
    assert r.results[0].verdict == Verdict.NEUTRAL
    assert r.results[0].is_hallucination


def test_contradiction():
    src = "Ali okula gitti ve dersi dinledi."
    r = make().verify(src, "Ali okula gitti ve dersi dinlemiş değil.")
    assert r.results[0].verdict == Verdict.CONTRADICTION


def test_numeric_guard_on_real_sample():
    ok = make().verify(SAMPLE, "Merkezin inşaatı 2027 yılı sonunda tamamlanacak.").results[0]
    assert ok.verdict == Verdict.ENTAILMENT
    bad = make().verify(SAMPLE, "Merkezin inşaatı 2028 yılı sonunda tamamlanacak.").results[0]
    assert bad.verdict == Verdict.NEUTRAL and "2028" in bad.reason
    off = make(check_numbers=False).verify(SAMPLE, "Merkezin inşaatı 2028 yılı sonunda tamamlanacak.")
    assert off.results[0].verdict == Verdict.ENTAILMENT


def test_faithfulness_score_and_single_batch_call():
    v = make()
    r = v.verify(SRC, "Ankara Türkiye'nin başkentidir. Ankara dünyanın en büyük şehridir.")
    assert r.faithfulness_score == 0.5
    assert len(r.hallucinated) == 1
    assert v.backend.calls == 1  # tüm cümleler tek toplu çağrıda


def test_retrieval_finds_relevant_window_in_long_source():
    filler = [f"Alakasız bir konu hakkında bilgi {i} verildi." for i in range(10)]
    key = "Belediye yeni metro hattını kasımda açtı."
    src = " ".join(filler[:8] + [key] + filler[8:])
    r = make(window_sizes=(2,), top_k_windows=2).verify(src, "Belediye yeni metro hattını kasımda açtı.")
    assert r.results[0].verdict == Verdict.ENTAILMENT
    assert "metro" in r.results[0].evidence


def test_empty_inputs():
    v = make()
    assert v.verify(SRC, "").is_empty
    assert v.verify("", "Bir cümle.").is_empty


def test_json_roundtrip():
    d = json.loads(make().verify(SRC, "Ankara Türkiye'nin başkentidir.").to_json())
    assert d["results"][0]["ui_color"] == "green"


# ------------------------------------------------- K3 arayüzü + FactCheckNLI
class FakeK3:
    """K3'ün TurkishT5Summarizer.summarize(text, max_length, min_length) imzasını taklit eder."""

    def summarize(self, text, max_length=128, min_length=25):
        return "<extra_id_0> Merkezin inşaatı 2027 yılı sonunda tamamlanacak. Rektör istifa etti."


def test_summarize_and_verify_end_to_end():
    out = summarize_and_verify(FakeK3(), SAMPLE, verifier=make(), max_length=64)
    assert out.summary.startswith("Merkezin")          # sentinel temizlendi
    assert [r.ui_color for r in out.report.results] == ["green", "red"]


def test_factcheck_nli_verify_claim_contract():
    class Stub(FactCheckNLI):
        def __init__(self):  # model yükleme
            pass

        def predict_proba(self, pairs):
            return [(0.1, 0.2, 0.7)]

    res = Stub().verify_claim("öncül", "hipotez")
    assert res["label"] == "contradiction" and abs(res["confidence"] - 0.7) < 1e-9
    assert set(res["probs"]) == {"entailment", "neutral", "contradiction"}


# ----------------------------------------------- Hafta 8-10 eklemeleri
def test_clean_summary_fixes_k3_detokenization_spacing():
    assert clean_summary("Üniversitesi , Tınaztepe duyurdu .") == "Üniversitesi, Tınaztepe duyurdu."


class LongPremisePenalty(NLIBackend):
    """Uzun öncülde entailment'ı seyrelten gerçek NLI davranışını taklit eder."""

    def predict_proba(self, pairs):
        return [(0.92, 0.06, 0.02) if len(p.split()) <= len(h.split()) + 3 else (0.57, 0.42, 0.01)
                for p, h in pairs]


def test_multiscale_windows_avoid_dilution_false_alarm():
    src = "Birinci cümle burada geçiyor. İkinci cümle başka bir şeyden söz eder. Üçüncü cümle de vardır."
    hyp = "Birinci cümle burada geçiyor."
    only3 = GuardrailVerifier(GuardrailConfig(window_sizes=(3,), entailment_threshold=0.6, concat_top_k=0), backend=LongPremisePenalty())
    multi = GuardrailVerifier(GuardrailConfig(window_sizes=(1, 3), entailment_threshold=0.6, concat_top_k=0), backend=LongPremisePenalty())
    assert only3.verify(src, hyp).results[0].is_hallucination      # eski davranış: yanlış alarm
    assert not multi.verify(src, hyp).results[0].is_hallucination  # düzeltildi


def test_retrievers_rank_relevant_window_first():
    from src.guardrail.retrieval import LexicalRetriever
    wins = ["Hava bugün çok güzel.", "Belediye yeni metro hattını açtı.", "Maç akşam oynanacak."]
    assert LexicalRetriever().rank(["Metro hattı açıldı."], wins, 1) == [[1]]


def test_metrics_binary_and_calibration():
    from src.guardrail.metrics import binary_halluc, calibration
    b = binary_halluc(["entailment", "neutral", "contradiction", "neutral"],
                      ["entailment", "neutral", "entailment", "contradiction"])
    assert (b["tp"], b["fp"], b["fn"], b["tn"]) == (2, 0, 1, 1)
    rows, ece = calibration([0.9, 0.9, 0.5], [True, False, True])
    assert 0 <= ece <= 1 and sum(r["n"] for r in rows) == 3


def test_summarize_and_verify_forwards_length_mode():
    seen = {}

    class K3:
        def summarize(self, text, length_mode="orta", **kw):
            seen["mode"] = length_mode
            return "Merkezin inşaatı 2027 yılı sonunda tamamlanacak."

    out = summarize_and_verify(K3(), SAMPLE, verifier=make(), length_mode="uzun")
    assert seen["mode"] == "uzun" and out.report.faithfulness_score == 1.0


# ---------------------------------------------------------------- varlık koruması
def test_missing_entities_basic():
    from src.guardrail.text_utils import missing_entities
    src = "Esenler'de elektrik kesintisi yapılacak. BEDAŞ açıklama yaptı."
    assert missing_entities("Kocaeli’nin Kemer ilçesinde kaza oldu.", src) == {"kocaeli", "kemer"}
    assert missing_entities("BEDAŞ, Esenler’deki kesintiyi duyurdu.", src) == set()
    assert missing_entities("ATV ekranlarında yayınlanacak.", src) == {"atv"}


def test_missing_entities_tolerates_suffixes_and_sentence_start():
    from src.guardrail.text_utils import missing_entities
    src = "Rusya Dostluk ve Kültür Derneği, Gaziantepspor maçını izledi."
    assert missing_entities("Rusya Dostluk Derneği'nin etkinliği.", src) == set()
    # cümle başındaki sıradan büyük harfli sözcük isim sayılmaz
    assert missing_entities("Bugün dernek toplandı.", src) == set()
    # "Gaziantep" ile "gazından" gibi kısa önek çakışması eşleşme sayılmaz
    assert missing_entities("Gaziantep'te kaza.", "Sobadan sızan gazından etkilendi.") == {"gaziantep"}


class _ConstNLI(NLIBackend):
    def __init__(self, e):
        self.e = e

    def predict_proba(self, pairs):
        return [(self.e, 1 - self.e, 0.0) for _ in pairs]


def test_entity_guard_downgrades_entailment():
    v = GuardrailVerifier(GuardrailConfig(), backend=_ConstNLI(0.95))
    rep = v.verify("Esenler'de kesinti yapılacak.", "Bayrampaşa'da kesinti yapılacak.")
    r = rep.results[0]
    assert r.verdict == Verdict.NEUTRAL and r.reason.startswith("entity_mismatch")
    v2 = GuardrailVerifier(GuardrailConfig(check_entities=False), backend=_ConstNLI(0.95))
    assert v2.verify("Esenler'de kesinti yapılacak.", "Bayrampaşa'da kesinti yapılacak.").results[0].verdict == Verdict.ENTAILMENT


def test_concat_window_joins_top_sentences_in_source_order():
    src = "Ali dün İzmir'e gitti. Hava çok güzeldi. Ali orada bir ev satın aldı."
    m = split_and_match(src, "Ali İzmir'de ev satın aldı.", (1,), 1, 6, concat_top_k=2)[0]
    assert m["window_ids"][-1] == -1
    assert m["premises"][-1] == "Ali dün İzmir'e gitti. Ali orada bir ev satın aldı."
    assert split_and_match(src, "Ali gitti.", (1,), 1, 6)[0]["window_ids"].count(-1) == 0


def test_eval_calibration_metrics():
    from src.guardrail.eval_calibration import fer, prf
    rows = [dict(summ="a", label="uydurma", flag=True), dict(summ="a", label="sadik", flag=False),
            dict(summ="b", label="uydurma", flag=False), dict(summ="b", label="sadik", flag=True),
            dict(summ="b", label="", flag=True)]
    assert prf(rows)[:3] == (0.5, 0.5, 0.5)
    f = fer(rows)
    assert f["fer0"] == 0.5 and f["fer1"] == 0.5 and f["sfer0"] == 1.0 and f["sfer1"] == 0.5 and f["lost"] == 0.5


# ------------------------------------------------- Hafta 9 K1 & K4 entegrasyonu
import hashlib  # noqa: E402

import numpy as np  # noqa: E402

from src.guardrail.retrieval import (  # noqa: E402
    HybridRetriever, LexicalRetriever, SemanticRetriever, TurkishBM25Retriever, make_retriever,
    tokenize_tr_lexical)
from src.guardrail.sentence_matcher import bounded_windows, source_sentences  # noqa: E402
from src.utils.chunker import DummyTokenizer, SentenceChunker  # noqa: E402


class HashEncoder:
    """Model indirmeden SemanticRetriever testi: kelime + 3-gram karma vektörü (K1'in DummyHashEmbedder'ı)."""

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
        vecs = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize_tr_lexical(t)
            feats = list(toks) + [w[k:k + 3] for w in toks if len(w) >= 4 for k in range(len(w) - 2)]
            for f in feats:
                vecs[i, int.from_bytes(hashlib.blake2b(f.encode(), digest_size=4).digest(), "little") % 256] += 1
            n = np.linalg.norm(vecs[i])
            if n:
                vecs[i] /= n
        return vecs


_WINS = [
    "Merkez Bankası politika faizini yüzde 45'te sabit tuttu.",
    "Ümraniye-Göztepe metro hattı 11 istasyondan oluşuyor ve saatte 44 bin yolcu taşıyacak.",
    "Milli voleybol takımı İtalya'yı 3-0 yenerek yarı finale yükseldi.",
]
_HYPS = ["Metro hattı 11 istasyonlu.", "Voleybol takımı İtalya'ya 3-2 yenildi.", "Merkez Bankası faizi sabit bıraktı."]


def test_tokenize_tr_lexical_keeps_numbers_and_folds():
    toks = tokenize_tr_lexical("Türkiye'nin 2026 enflasyonu %10,61 oldu, AB ve TL etkilendi.")
    assert "turki" in toks and "2026" in toks and "10.61" in toks and "ab" in toks and "tl" in toks
    assert "oldu" not in toks  # stopword
    assert tokenize_tr_lexical("Universitesi") == tokenize_tr_lexical("Üniversitesi")


def test_all_retrievers_rank_relevant_window_first():
    sem = SemanticRetriever(encoder=HashEncoder())
    for r in (LexicalRetriever(), TurkishBM25Retriever(), sem, HybridRetriever(sem)):
        assert [row[0] for row in r.rank(_HYPS, _WINS, 1)] == [1, 2, 0], type(r).__name__
        assert r.rank(_HYPS, _WINS, 5) == [[0, 1, 2]] * 3  # pencere sayısı <= top_k


def test_make_retriever_bm25_default_b():
    r = make_retriever("bm25")
    assert isinstance(r, TurkishBM25Retriever) and r.b == 0.75
    v = GuardrailVerifier(GuardrailConfig(retriever="bm25"), backend=KeywordBackend())
    assert isinstance(v.retriever, TurkishBM25Retriever)


def test_k1_splitter_keeps_military_ranks():
    t = "Eski Tuğg. Ahmet Kaya ifade verdi. Duruşma ertelendi."
    assert source_sentences(t, "k4") == ["Eski Tuğg.", "Ahmet Kaya ifade verdi.", "Duruşma ertelendi."]
    assert source_sentences(t, "k1") == ["Eski Tuğg. Ahmet Kaya ifade verdi.", "Duruşma ertelendi."]


def test_bounded_windows_respect_token_budget():
    ch = SentenceChunker(DummyTokenizer(), max_tokens=20, overlap_sentences=0)
    long_sent = "Uzun " + ", ".join(" ".join(["abcde"] * 6) for _ in range(5)) + " bitti."
    text = "Kısa giriş cümlesi. " + long_sent + " Kısa son cümle."
    sents = source_sentences(text, "k1", ch, 20)
    assert len(sents) > 3 and all(ch.count_tokens(s) <= 20 for s in sents)  # uzun cümle parçalandı
    wins = bounded_windows(sents, (1, 3), 1, ch, 20)
    assert wins and all(ch.count_tokens(w) <= 20 for w in wins)
    # koruma kapalıyken 3 cümlelik pencere bütçeyi aşar
    assert any(ch.count_tokens(w) > 20 for w in bounded_windows(sents, (3,), 1))


def test_verifier_uses_chunker_when_backend_has_tokenizer():
    class TokBackend(KeywordBackend):
        tokenizer = DummyTokenizer()

    v = GuardrailVerifier(GuardrailConfig(), backend=TokBackend())
    assert v.chunker is not None and v.chunker.max_tokens == 256
    assert make().chunker is None  # tokenizer'sız sahte arka uçta koruma atlanır
    assert GuardrailVerifier(GuardrailConfig(max_window_tokens=None), backend=TokBackend()).chunker is None


def test_sentence_and_evidence_spans_for_k5():
    source = "Belediye yeni metro hattını açtı. Hat 12 istasyondan oluşuyor."
    summary = "Belediye yeni metro hattını açtı. Hat 12 istasyondan oluşuyor."
    rep = make().verify(source, summary)
    for r in rep.results:
        a, b = r.sentence_span
        assert rep.summary[a:b] == r.sentence
        if r.evidence_span:
            a, b = r.evidence_span
            assert source[a:b] == r.evidence
    d = rep.results[0].to_dict()
    assert "sentence_span" in d and "evidence_span" in d
