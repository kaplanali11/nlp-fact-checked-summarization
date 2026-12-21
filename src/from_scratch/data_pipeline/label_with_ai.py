"""
AŞAMA 1b — LLM ile hizli ve kotaya dost paket etiketleme (sadik 2 cumlelik ozet + onemli cumle indeksleri).

Kullanim:
    python -m src.from_scratch.data_pipeline.label_with_ai --limit 1500 --gold-size 50 --batch-articles 8
    python -m src.from_scratch.data_pipeline.label_with_ai --provider mock --limit 20

Avantaj: `--batch-articles 8` ile tek Gemini API isteginde 8 haber birden etiketlenir:
    1.500 haber ≈ sadece ~190 API istegi (~18-22 dk), ucretsiz gunluk kotaya takilmaz.
    Ayrica bir modelin gunluk kotasi dolarsa (HTTP 429) otomatik yedek Gemini Flash modeline gecer.
Cikti: data/custom/my_labeled_news.jsonl (satir satir append + flush; kesilirse kaldigi yerden devam eder)
Her kayit: source, url, title, text, sentences, labels(0/1), summary
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set

from ..tokenizer_bpe import split_sentences

DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "openai": "gpt-4o-mini", "ollama": "llama3.1"}
GEMINI_FALLBACK_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.0-flash",
]
_ACTIVE_GEMINI_IDX = 0
_DISCOVERED_GEMINI: Optional[List[str]] = None


def _get_gemini_chain(key: str) -> List[str]:
    """API anahtarinin erisebildigi aktif Gemini Flash/Lite modellerini otomatik kesfeder (404 hatasini onler)."""
    global _DISCOVERED_GEMINI
    if _DISCOVERED_GEMINI is not None:
        return _DISCOVERED_GEMINI
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
        with urllib.request.urlopen(url, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        avail = []
        for m in data.get("models", []):
            name = m.get("name", "").replace("models/", "")
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" in methods and "gemini" in name and ("flash" in name or "lite" in name):
                if "tts" not in name and "image" not in name and "vision" not in name and "audio" not in name:
                    avail.append(name)
        # Lite ve yeni surumleri one al (kota dostu + hizli)
        avail.sort(key=lambda n: ("lite" not in n, "3.5" not in n, n))
        if avail:
            _DISCOVERED_GEMINI = avail
            print(f"  [Gemini Otomatik Kesif] Aktif modeller: {avail[:4]}")
            return _DISCOVERED_GEMINI
    except Exception:
        pass
    _DISCOVERED_GEMINI = list(GEMINI_FALLBACK_CHAIN)
    return _DISCOVERED_GEMINI


# ----------------------------------------------------------------------------- LLM baglantisi
def load_env() -> None:
    """Basit .env okuyucu. Var olan ortam degiskenlerini ezmez."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (".env", os.path.join(here, "..", ".env")):
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _post_json(url: str, payload: dict, headers: Optional[dict] = None, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _mock_llm(prompt: str) -> str:
    """API'siz deneme: tekli veya coklu paket prompt'unda her haberin ilk 2 cumlesini secer."""
    if "HABER_PAKETI" in prompt:
        blocks = re.split(r"=== HABER #(\d+) ===", prompt)[1:]
        items = []
        for k in range(0, len(blocks), 2):
            doc_id = int(blocks[k])
            sents = re.findall(r"^\[(\d+)\] (.*)$", blocks[k + 1], flags=re.M)
            chosen = sents[:2]
            items.append({
                "doc_id": doc_id,
                "summary": " ".join(s for _, s in chosen),
                "selected_ids": [int(i) for i, _ in chosen],
            })
        return json.dumps({"items": items}, ensure_ascii=False)
    sents = re.findall(r"^\[(\d+)\] (.*)$", prompt, flags=re.M)
    chosen = sents[:2]
    return json.dumps(
        {"summary": " ".join(s for _, s in chosen), "selected_ids": [int(i) for i, _ in chosen]},
        ensure_ascii=False,
    )


def _require_key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        raise SystemExit(
            f"{name} bos! Proje kokundeki .env dosyasini ac ve '{name}=...' satirini doldur\n"
            "(Gemini icin ucretsiz anahtar: https://aistudio.google.com/apikey). API'siz deneme icin: --provider mock"
        )
    return key


DEFAULT_SLEEP = {"gemini": 6.0, "openai": 0.5, "ollama": 0.0, "mock": 0.0}
RETRY_CODES = {429, 500, 502, 503, 504}


def call_llm(prompt: str, provider: Optional[str] = None, retries: int = 6) -> str:
    """TEK DEGISIM NOKTASI: kendi LLM'ini baglamak icin bu fonksiyon kullanilir. Ham metin (JSON) doner."""
    global _ACTIVE_GEMINI_IDX
    provider = (provider or os.environ.get("LLM_PROVIDER", "gemini")).lower()
    if provider == "mock":
        return _mock_llm(prompt)

    explicit_model = os.environ.get("LLM_MODEL", "").strip()
    last: Exception = RuntimeError("bilinmeyen hata")

    for attempt in range(retries):
        if provider == "gemini" and not explicit_model:
            chain = _get_gemini_chain(_require_key("GEMINI_API_KEY"))
            model = chain[_ACTIVE_GEMINI_IDX % len(chain)]
        else:
            model = explicit_model or DEFAULT_MODELS.get(provider, "")
        try:
            if provider == "gemini":
                key = _require_key("GEMINI_API_KEY")
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
                out = _post_json(
                    url,
                    {
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
                    },
                )
                return out["candidates"][0]["content"]["parts"][0]["text"]
            if provider == "openai":
                out = _post_json(
                    "https://api.openai.com/v1/chat/completions",
                    {
                        "model": model,
                        "temperature": 0.2,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    {"Authorization": f"Bearer {_require_key('OPENAI_API_KEY')}"},
                )
                return out["choices"][0]["message"]["content"]
            if provider == "ollama":
                host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
                out = _post_json(
                    f"{host}/api/generate",
                    {"model": model, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0.2}},
                    timeout=600,
                )
                return out["response"]
            raise ValueError(f"Bilinmeyen saglayici: {provider}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:400]
            if provider == "gemini" and not explicit_model and e.code in (404, 429):
                # Gunluk kota dolduysa veya model kapaliysa siradaki ucretsiz Gemini Flash modeline gec
                prev_m = model
                chain = _get_gemini_chain(_require_key("GEMINI_API_KEY"))
                _ACTIVE_GEMINI_IDX = (_ACTIVE_GEMINI_IDX + 1) % len(chain)
                next_m = chain[_ACTIVE_GEMINI_IDX]
                wait = 8 if e.code == 429 else 1
                print(f"  [KOTA/MODEL GECISI] {prev_m} HTTP {e.code} verdi -> {next_m} modeline geciliyor ({wait}s bekleme)...")
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                time.sleep(wait)
                continue
            if e.code in RETRY_CODES:
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                wait = min(60, 12 * (attempt + 1)) if e.code == 429 else 2 ** attempt * 2
                print(f"  [BEKLE] HTTP {e.code}, {wait} sn sonra tekrar ({attempt + 1}/{retries})")
                time.sleep(wait)
                continue
            raise RuntimeError(
                f"HTTP {e.code} (kalici hata): {detail}\n"
                "Ipucu: 400/404 -> LLM_MODEL gecersiz; 401/403 -> API anahtari hatali/yetkisiz."
            ) from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as e:
            last = e
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"LLM cagrisi {retries} denemede basarisiz: {last}")


# ----------------------------------------------------------------------------- prompt / dogrulama
def build_prompt(title: str, sentences: List[str]) -> str:
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))
    return (
        "Aşağıda numaralandırılmış cümlelerden oluşan bir Türkçe haber var.\n"
        "Görevin: (1) haberin SADIK, tam 2 cümlelik özetini yaz; (2) özete girmesi gereken en önemli 1-3 cümlenin "
        "indeksini seç.\n"
        "Kurallar:\n"
        "- Özette kaynak metindeki tarih, sayı, yüzde ve kısıtları AYNEN koru; kaynakta olmayan hiçbir bilgi, sayı, "
        "isim ekleme.\n- Yorum katma, tahmin yürütme.\n- Cümle indeksleri 0'dan başlar.\n"
        "- SADECE geçerli JSON döndür, başka metin yazma. Biçim:\n"
        '{"summary": "<2 cümlelik özet>", "selected_ids": [<indeks>, ...]}\n\n'
        f"BAŞLIK: {title}\n\nCÜMLELER:\n{numbered}\n"
    )


def build_batch_prompt(batch_items: List[Dict[str, Any]]) -> str:
    """Coklu haberi tek istekte etiketlemek icin HABER_PAKETI prompt'u olusturur."""
    parts = [
        "HABER_PAKETI: Aşağıda birden fazla Türkçe haber numaralı cümleleriyle verilmiştir.\n"
        "Her haber için:\n"
        "1) Kaynak metindeki tarih, sayı ve yüzdeleri AYNEN koruyan, dışarıdan hiçbir bilgi veya sayı EKLEMEYEN "
        "tam 2 cümlelik sadık Türkçe özet (`summary`) yaz.\n"
        "2) Özete girmesi gereken en önemli 1-3 cümlenin 0-tabanlı indekslerini (`selected_ids`) seç.\n"
        "SADECE aşağıdaki geçerli JSON biçimini döndür:\n"
        '{"items": [{"doc_id": 0, "summary": "...", "selected_ids": [0, 1]}, ...]}\n'
    ]
    for idx, it in enumerate(batch_items):
        numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(it["sentences"]))
        parts.append(f"\n=== HABER #{idx} ===\nBAŞLIK: {it['title']}\nCÜMLELER:\n{numbered}\n")
    return "\n".join(parts)


def parse_llm_json(raw: str) -> Optional[Dict[str, Any]]:
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    for candidate in (raw, *re.findall(r"\{.*\}", raw, flags=re.S)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list):
                return {"items": obj}
        except json.JSONDecodeError:
            continue
    return None


def _norm_nums(text: str) -> Set[str]:
    return {re.sub(r"[.,]", "", n).lstrip("0") or "0" for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def validate(obj: Optional[Dict[str, Any]], n_sent: int, source_text: str, check_numbers: bool = True) -> Optional[str]:
    """Gecerliyse None, degilse hata nedenini doner."""
    if not obj:
        return "json_parse"
    summary, ids = obj.get("summary"), obj.get("selected_ids")
    if not isinstance(summary, str) or len(summary.split()) < 4:
        return "summary_bad"
    if not isinstance(ids, list) or not ids or not all(isinstance(i, int) and 0 <= i < n_sent for i in ids):
        return "ids_bad"
    if len(set(ids)) > 3:
        return "ids_too_many"
    if check_numbers and not _norm_nums(summary) <= _norm_nums(source_text):
        return "number_not_in_source"
    return None


# ----------------------------------------------------------------------------- gold split
def make_gold_split(labeled_path: str, gold_path: str, n: int, seed: int = 42) -> int:
    """Etiketli kayitlardan n tanesini gold_test.jsonl'e kopyalar."""
    if n <= 0 or os.path.exists(gold_path) or not os.path.exists(labeled_path):
        return 0
    records = [json.loads(l) for l in open(labeled_path, encoding="utf-8") if l.strip()]
    random.Random(seed).shuffle(records)
    with open(gold_path, "w", encoding="utf-8") as f:
        for r in records[:n]:
            f.write(json.dumps({**r, "verified": False}, ensure_ascii=False) + "\n")
    print(f"Gold set olusturuldu: {gold_path} ({min(n, len(records))} kayit).")
    return min(n, len(records))


# ----------------------------------------------------------------------------- ana akis
def main(argv=None) -> Dict[str, int]:
    load_env()
    ap = argparse.ArgumentParser(description="LLM ile ozet + onemli cumle etiketleme")
    ap.add_argument("--input", default="data/custom/raw_news.csv")
    ap.add_argument("--output", default="data/custom/my_labeled_news.jsonl")
    ap.add_argument("--provider", default=None, help="gemini|openai|ollama|mock")
    ap.add_argument("--limit", type=int, default=0, help="en fazla N YENI haber etiketle (0 = hepsi)")
    ap.add_argument("--batch-articles", type=int, default=8, help="tek LLM isteginde etiketlenecek haber sayisi")
    ap.add_argument("--max-sentences", type=int, default=35)
    ap.add_argument("--min-sentences", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=None)
    ap.add_argument("--keep-unfaithful-numbers", action="store_true")
    ap.add_argument("--gold-size", type=int, default=0)
    ap.add_argument("--gold-path", default="data/custom/gold_test.jsonl")
    ap.add_argument("--backup-dir", default=None, help="her 40 kayitta bir yedeklenecek Drive klasoru")
    args = ap.parse_args(argv)

    prov = (args.provider or os.environ.get("LLM_PROVIDER", "gemini")).lower()
    sleep_s = args.sleep if args.sleep is not None else DEFAULT_SLEEP.get(prov, 1.0)
    batch_n = max(1, args.batch_articles)
    print(
        f"Saglayici={prov} | paket={batch_n} haber/istek | bekleme={sleep_s}s"
    )

    done: Set[str] = set()
    if os.path.exists(args.output):
        done = {json.loads(l)["url"] for l in open(args.output, encoding="utf-8") if l.strip()}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    csv.field_size_limit(10 ** 9)
    stats = {"labeled": 0, "skipped_done": 0, "skipped_short": 0, "rejected": 0, "api_calls": 0}

    pending: List[Dict[str, Any]] = []
    with open(args.input, encoding="utf-8", newline="") as fin:
        for row in csv.DictReader(fin):
            if row["url"] in done:
                stats["skipped_done"] += 1
                continue
            sentences = split_sentences(row["text"])[: args.max_sentences]
            if len(sentences) < args.min_sentences:
                stats["skipped_short"] += 1
                continue
            pending.append({"row": row, "title": row.get("title", ""), "sentences": sentences})
            if args.limit and len(pending) >= args.limit:
                break

    with open(args.output, "a", encoding="utf-8") as fout:
        for start in range(0, len(pending), batch_n):
            chunk = pending[start : start + batch_n]
            if len(chunk) == 1:
                raw = call_llm(build_prompt(chunk[0]["title"], chunk[0]["sentences"]), provider=args.provider)
                parsed = parse_llm_json(raw)
                results_map = {0: parsed} if parsed else {}
            else:
                raw = call_llm(build_batch_prompt(chunk), provider=args.provider)
                parsed = parse_llm_json(raw)
                items = (parsed or {}).get("items", [])
                results_map = {
                    it.get("doc_id", idx): it
                    for idx, it in enumerate(items)
                    if isinstance(it, dict)
                }
            stats["api_calls"] += 1

            for idx, item in enumerate(chunk):
                obj = results_map.get(idx)
                sentences = item["sentences"]
                row = item["row"]
                err = validate(
                    obj, len(sentences), " ".join(sentences), check_numbers=not args.keep_unfaithful_numbers
                )
                if err:
                    stats["rejected"] += 1
                    print(f"  [RED:{err}] {row['url'][:70]}")
                    continue
                ids = set(obj["selected_ids"])
                rec = {
                    "source": row.get("source", ""),
                    "url": row["url"],
                    "title": item["title"],
                    "text": row["text"],
                    "sentences": sentences,
                    "labels": [1 if i in ids else 0 for i in range(len(sentences))],
                    "summary": obj["summary"].strip(),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["labeled"] += 1
            fout.flush()
            os.fsync(fout.fileno())
            print(f"[İstek #{stats['api_calls']} | Etiketlenen: {stats['labeled']}/{len(pending)} | Red: {stats['rejected']}]")

            if args.backup_dir and os.path.isdir(args.backup_dir) and stats["labeled"] % 40 < batch_n:
                import shutil
                shutil.copy(args.output, os.path.join(args.backup_dir, os.path.basename(args.output)))

            if start + batch_n < len(pending) and sleep_s > 0:
                time.sleep(sleep_s)

    made = make_gold_split(args.output, args.gold_path, args.gold_size)
    if args.backup_dir and os.path.isdir(args.backup_dir):
        import shutil
        for p in (args.output, args.gold_path):
            if os.path.exists(p):
                shutil.copy(p, os.path.join(args.backup_dir, os.path.basename(p)))
    print(f"Bitti: {stats} gold={made} -> {args.output}")
    return stats


if __name__ == "__main__":
    main()
