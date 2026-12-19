"""
Rol: K3 - Seq2Seq Model Uzmani (K3-v2 Veri Kurasyonu)
Gorev: Modelin ilk cumleyi kopyalamasini (Lead-1 bias) VE metin disi bilgi uydurmasini (hallucination)
       ayni anda engellemek icin cok kaynakli "Soyutlayici ama Sadik" (Abstractive & Faithful) egitim
       veri seti olusturmak.

Birlestirilen 4 Veri Kaynagi:
  1) K1 TR-News (`train_clean.csv` / `val_clean.csv`) -> kopyaci ve clickbait orneklerden arindirilmis en iyi haberler
  2) BBC Turkce XL-Sum (`csebuetnlp/xlsum`, `turkish`) -> profesyonel editor yazimi yuksek soyutlamali haber ozetleri
  3) Turkce Vikipedi (`musabg/wikipedia-tr-summarization`) -> haber disi genel/ansiklopedik metin genellemesi (canli demo icin)
  4) Kendi Topladigimiz Guncel Haberler (`my_labeled_news.jsonl`, varsa) -> 2026 guncel haber dili

Kalite Suzgeci (Her ornek icin zorunlu kosullar):
  - Sayi Sadakati     : Ozette gecen TUM sayilar/yuzdeler kaynak metinde birebir gecmeli (uydurma sayi = %0).
  - Kavram Sadakati   : Ozetteki icerik kelimelerinin en az `min_unigram_recall` kadari kaynakta bulunmali (clickbait elenir).
  - Soyutlayicilik    : Ozetteki 3-gramlarin en az `min_novel_3gram` kadari YENI olmali (kopyala-yapistir elenir).
  - Lead-1 Siniri     : Ozet ile haberin ilk cumlesi arasindaki Jaccard benzerligi `max_lead1_jaccard` altinda olmali.
  - Uzunluk Dengesi   : Ozet cok kisa baslik (<12 kelime) veya asiri uzun (>65 kelime) olmamali.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip())


def tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def word_tokens(text: str) -> List[str]:
    return re.findall(r"[^\W_]+", tr_lower(text), flags=re.UNICODE)


def extract_numbers(text: str) -> Set[str]:
    """Metindeki sayilari normalize ederek cikarir (orn. '1.250' ve '1250' eslesir)."""
    nums: Set[str] = set()
    for raw in re.findall(r"\d+(?:[.,]\d+)*", text):
        cleaned = re.sub(r"[.,]", "", raw).lstrip("0") or "0"
        nums.add(cleaned)
    return nums


def first_sentence(text: str) -> str:
    parts = _SENT_SPLIT_RE.split(text.strip(), maxsplit=1)
    return parts[0] if parts else text


def compute_pair_quality(source: str, summary: str) -> Dict[str, float | bool]:
    """(kaynak, ozet) ciftinin soyutlayicilik ve sadakat metriklerini hesaplar."""
    s_toks = word_tokens(source)
    p_toks = word_tokens(summary)
    if len(s_toks) < 35 or len(p_toks) < 8:
        return {"valid": False}

    # 1) Sayi sadakati: ozette kaynakta olmayan hicbir sayi olamaz
    s_nums = extract_numbers(source)
    p_nums = extract_numbers(summary)
    numbers_faithful = p_nums.issubset(s_nums)

    # 2) Kavram kapsama (unigram recall): ozet kelimelerinin ne kadari kaynakta geciyor?
    #    Turkce ekler nedeniyle ilk 5 karakterlik kok yaklasimi (prefix-5) ile de desteklenir
    s_set = set(s_toks)
    s_stems = {w[:5] for w in s_toks if len(w) >= 5}
    content_words = [w for w in p_toks if len(w) >= 3]
    if not content_words:
        return {"valid": False}
    grounded = sum(1 for w in content_words if (w in s_set or (len(w) >= 5 and w[:5] in s_stems)))
    unigram_recall = grounded / len(content_words)

    # 3) Soyutlayicilik: yeni 3-gram yuzdesi
    if len(p_toks) < 3:
        return {"valid": False}
    s_3grams = set(zip(s_toks, s_toks[1:], s_toks[2:]))
    p_3grams = list(zip(p_toks, p_toks[1:], p_toks[2:]))
    novel_3gram = sum(1 for ng in p_3grams if ng not in s_3grams) / len(p_3grams)

    # 4) Lead-1 kopya orani (ilk cumle ile Jaccard)
    l1_toks = set(word_tokens(first_sentence(source)))
    p_set = set(p_toks)
    lead1_jaccard = len(l1_toks & p_set) / max(len(l1_toks | p_set), 1)

    return {
        "valid": True,
        "numbers_faithful": numbers_faithful,
        "unigram_recall": unigram_recall,
        "novel_3gram": novel_3gram,
        "lead1_jaccard": lead1_jaccard,
        "summary_words": len(p_toks),
        "source_words": len(s_toks),
    }


def filter_records(
    pairs: Iterable[Tuple[str, str, str]],
    max_keep: int,
    min_novel_3gram: float = 0.42,
    max_lead1_jaccard: float = 0.60,
    min_unigram_recall: float = 0.62,
    min_summary_words: int = 13,
    max_summary_words: int = 65,
    seen_hashes: Optional[Set[int]] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """(domain, text, summary) uclulerini suzer; en dengeli (soyut + sadik) ornekleri dondurur."""
    seen = seen_hashes if seen_hashes is not None else set()
    stats = {
        "total_seen": 0,
        "rej_length": 0,
        "rej_unfaithful_num": 0,
        "rej_low_grounding": 0,
        "rej_copy_paste": 0,
        "rej_dup": 0,
        "accepted": 0,
    }
    scored_pool: List[Tuple[float, Dict[str, str]]] = []

    for domain, raw_src, raw_sum in pairs:
        stats["total_seen"] += 1
        src = normalize_text(raw_src)
        summ = normalize_text(raw_sum)
        key = hash(src[:250] + "||" + summ)
        if key in seen:
            stats["rej_dup"] += 1
            continue

        q = compute_pair_quality(src, summ)
        if not q.get("valid") or not (min_summary_words <= int(q["summary_words"]) <= max_summary_words):
            stats["rej_length"] += 1
            continue
        if not q["numbers_faithful"]:
            stats["rej_unfaithful_num"] += 1
            continue
        if float(q["unigram_recall"]) < min_unigram_recall:
            stats["rej_low_grounding"] += 1
            continue
        if float(q["novel_3gram"]) < min_novel_3gram or float(q["lead1_jaccard"]) > max_lead1_jaccard:
            stats["rej_copy_paste"] += 1
            continue

        seen.add(key)
        stats["accepted"] += 1
        # Kalite puani: hem yuksek kavram sadakati hem tatli nokta soyutlama (%50-%80 yeni 3-gram) odullendirilir
        abstractive_bonus = 1.0 - abs(float(q["novel_3gram"]) - 0.65)
        quality_score = 0.6 * float(q["unigram_recall"]) + 0.4 * abstractive_bonus
        scored_pool.append((
            quality_score,
            {
                "domain": domain,
                "clean_text": src,
                "clean_summary": summ,
                "novel_3gram": f"{100 * float(q['novel_3gram']):.1f}",
                "grounding": f"{100 * float(q['unigram_recall']):.1f}",
            },
        ))
        # Havuz yeterince buyuduyse erken kes (hiz icin max_keep * 2.5 aday yeterli)
        if len(scored_pool) >= int(max_keep * 2.5):
            break

    scored_pool.sort(key=lambda x: x[0], reverse=True)
    kept = [item for _, item in scored_pool[:max_keep]]
    stats["kept_top"] = len(kept)
    return kept, stats


def build_curated_v2_dataset(
    output_dir: str | Path,
    k1_data_dir: Optional[str | Path] = None,
    custom_jsonl_path: Optional[str | Path] = None,
    n_tr_news: int = 20000,
    n_xlsum: int = 12000,
    n_wiki: int = 8000,
    n_val: int = 1500,
    use_xlsum: bool = True,
    use_wikipedia: bool = True,
    seed: int = 42,
    force_rebuild: bool = False,
) -> Path:
    """
    4 kaynagi birlestirip kalite suzgecinden gecirerek `output_dir/train_clean.csv` ve `val_clean.csv` uretir.
    Drive'da daha once uretilmisse dogrudan hazir olani dondurur (`force_rebuild=False`).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_out = out / "train_clean.csv"
    val_out = out / "val_clean.csv"
    meta_out = out / "curation_report.json"

    if not force_rebuild and train_out.exists() and val_out.exists():
        print(f"[K3-v2 Veri] Hazir suzulmus veri seti bulundu, yeniden islenmiyor: {out}")
        if meta_out.exists():
            print(meta_out.read_text(encoding="utf-8"))
        return out

    seen: Set[int] = set()
    all_train: List[Dict[str, str]] = []
    report: Dict[str, object] = {}

    # 1) Kendi topladigimiz & Gemini etiketli guncel haberler (varsa tamami oncelikli alinir)
    if custom_jsonl_path and Path(custom_jsonl_path).exists():
        print(f"[1/4] Kendi etiketli guncel haberlerimiz okunuyor: {custom_jsonl_path}")
        custom_pairs = []
        with open(custom_jsonl_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    custom_pairs.append(("custom_2026_news", d.get("text", ""), d.get("summary", "")))
        kept, st = filter_records(
            custom_pairs, max_keep=5000, min_novel_3gram=0.25, max_lead1_jaccard=0.75,
            min_unigram_recall=0.55, seen_hashes=seen,
        )
        all_train.extend(kept)
        report["custom_2026_news"] = st
        print(f"      -> Eklendi: {len(kept)} haber | {st}")

    # 2) K1 TR-News (train_clean.csv) -> en soyutlayici & sadik ornekler
    if k1_data_dir and (Path(k1_data_dir) / "train_clean.csv").exists() and n_tr_news > 0:
        tr_path = Path(k1_data_dir) / "train_clean.csv"
        print(f"[2/4] K1 TR-News suzuluyor (kopyaci ve clickbait spotlar eleniyor): {tr_path}")
        df_tr = pd.read_csv(tr_path, dtype=str, keep_default_na=False).sample(frac=1.0, random_state=seed)
        pairs_tr = (("tr_news", r.clean_text, r.clean_summary) for r in df_tr.itertuples(index=False))
        kept, st = filter_records(pairs_tr, max_keep=n_tr_news, seen_hashes=seen)
        all_train.extend(kept)
        report["tr_news"] = st
        print(f"      -> Eklendi: {len(kept)} altin TR-News ornegi | {st}")

    # 3) BBC Turkce XL-Sum (Hugging Face Hub - Parquet)
    if use_xlsum and n_xlsum > 0:
        try:
            from datasets import load_dataset

            print("[3/4] BBC Turkce XL-Sum (`csebuetnlp/xlsum`, `turkish`) indiriliyor ve suzuluyor...")
            ds_xl = load_dataset("csebuetnlp/xlsum", "turkish", split="train")
            ds_xl = ds_xl.shuffle(seed=seed)
            pairs_xl = (("bbc_xlsum_tr", row["text"], row["summary"]) for row in ds_xl)
            kept, st = filter_records(
                pairs_xl, max_keep=n_xlsum, min_novel_3gram=0.38, max_lead1_jaccard=0.65,
                min_unigram_recall=0.55, min_summary_words=11, seen_hashes=seen,
            )
            all_train.extend(kept)
            report["bbc_xlsum_tr"] = st
            print(f"      -> Eklendi: {len(kept)} BBC Turkce ornegi | {st}")
        except Exception as exc:
            print(f"      [UYARI] XL-Sum yuklenemedi ({exc}), diger kaynaklarla devam ediliyor.")

    # 4) Turkce Vikipedi / Genel Metin (`musabg/wikipedia-tr-summarization`)
    if use_wikipedia and n_wiki > 0:
        try:
            from datasets import load_dataset

            print("[4/4] Turkce Vikipedi (`musabg/wikipedia-tr-summarization`) indiriliyor ve suzuluyor...")
            ds_wk = load_dataset("musabg/wikipedia-tr-summarization", split="train")
            ds_wk = ds_wk.shuffle(seed=seed)
            pairs_wk = (("wikipedia_tr", row["text"], row["summary"]) for row in ds_wk)
            kept, st = filter_records(
                pairs_wk, max_keep=n_wiki, min_novel_3gram=0.35, max_lead1_jaccard=0.65,
                min_unigram_recall=0.58, min_summary_words=14, max_summary_words=75, seen_hashes=seen,
            )
            all_train.extend(kept)
            report["wikipedia_tr"] = st
            print(f"      -> Eklendi: {len(kept)} Vikipedi/genel yazi ornegi | {st}")
        except Exception as exc:
            print(f"      [UYARI] Wikipedia-TR yuklenemedi ({exc}), diger kaynaklarla devam ediliyor.")

    if len(all_train) < 100:
        raise RuntimeError(f"Suzulmus egitim ornegi sayisi cok az ({len(all_train)})! Veri yollarini kontrol edin.")

    full_df = pd.DataFrame(all_train).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Validation seti: K1 val_clean.csv varsa onun suzulmus kismi + karisik dogrulama, yoksa full_df'den ayir
    val_rows: List[Dict[str, str]] = []
    if k1_data_dir and (Path(k1_data_dir) / "val_clean.csv").exists():
        vdf = pd.read_csv(Path(k1_data_dir) / "val_clean.csv", dtype=str, keep_default_na=False)
        vpairs = (("val_tr_news", r.clean_text, r.clean_summary) for r in vdf.itertuples(index=False))
        val_rows, _ = filter_records(vpairs, max_keep=n_val, min_novel_3gram=0.35, seen_hashes=seen)

    if len(val_rows) < min(300, len(full_df) // 10):
        n_split = min(n_val, max(100, len(full_df) // 15))
        val_df = full_df.iloc[:n_split].reset_index(drop=True)
        train_df = full_df.iloc[n_split:].reset_index(drop=True)
    else:
        val_df = pd.DataFrame(val_rows).reset_index(drop=True)
        train_df = full_df

    report["final_counts"] = {
        "train_total": len(train_df),
        "val_total": len(val_df),
        "domain_breakdown": train_df["domain"].value_counts().to_dict(),
        "avg_novel_3gram_pct": round(train_df["novel_3gram"].astype(float).mean(), 2),
        "avg_grounding_pct": round(train_df["grounding"].astype(float).mean(), 2),
    }

    train_df[["clean_text", "clean_summary", "domain"]].to_csv(train_out, index=False, encoding="utf-8")
    val_df[["clean_text", "clean_summary", "domain"]].to_csv(val_out, index=False, encoding="utf-8")
    meta_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n✅ [K3-v2 Kurasyon Tamamlandi]")
    print(json.dumps(report["final_counts"], ensure_ascii=False, indent=2))
    return out
