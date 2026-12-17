"""
AŞAMA 1b — LLM ile etiketleme (sadik 2 cumlelik ozet + onemli cumle indeksleri).

Kullanim:
    python -m src.from_scratch.data_pipeline.label_with_ai --provider gemini --limit 300 --gold-size 40
    python -m src.from_scratch.data_pipeline.label_with_ai --provider mock --limit 20      # API'siz deneme (lead-2)

LLM baglantisi tek noktadan: call_llm(prompt). Saglayici/anahtar ortam degiskenlerinden (veya .env) okunur:
    LLM_PROVIDER = gemini | openai | ollama | mock     LLM_MODEL = (istege bagli, ornek: gemini-2.5-flash)
    GEMINI_API_KEY / OPENAI_API_KEY / OLLAMA_HOST(varsayilan http://localhost:11434)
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

DEFAULT_MODELS = {"gemini": "gemini-2.5-flash", "openai": "gpt-4o-mini", "ollama": "llama3.1"}


# ----------------------------------------------------------------------------- LLM baglantisi
def load_env() -> None:
    """Basit .env okuyucu (python-dotenv gerekmez). Var olan ortam degiskenlerini ezmez."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (".env", os.path.join(here, "..", ".env")):
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _post_json(url: str, payload: dict, headers: Optional[dict] = None, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _mock_llm(prompt: str) -> str:
    """API'siz deneme: ilk 2 cumleyi secer, ozet = o cumleler."""
    sents = re.findall(r"^\[(\d+)\] (.*)$", prompt, flags=re.M)
    chosen = sents[:2]
    return json.dumps({"summary": " ".join(s for _, s in chosen), "selected_ids": [int(i) for i, _ in chosen]},
                      ensure_ascii=False)


def _require_key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        raise SystemExit(
            f"{name} bos! Proje kokundeki .env dosyasini ac ve '{name}=...' satirini doldur\n"
            "(Gemini icin ucretsiz anahtar: https://aistudio.google.com/apikey). API'siz deneme icin: --provider mock")
    return key


# Saglayici basina istekler arasi varsayilan bekleme (ucretsiz kotalara takilmamak icin)
DEFAULT_SLEEP = {"gemini": 6.5, "openai": 0.5, "ollama": 0.0, "mock": 0.0}
RETRY_CODES = {429, 500, 502, 503, 504}


def call_llm(prompt: str, provider: Optional[str] = None, retries: int = 5) -> str:
    """TEK DEGISIM NOKTASI: kendi LLM'ini baglamak icin sadece bu fonksiyonu degistir. Ham metin (JSON) doner."""
    provider = (provider or os.environ.get("LLM_PROVIDER", "gemini")).lower()
    if provider == "mock":
        return _mock_llm(prompt)
    model = os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider, "")
    last: Exception = RuntimeError("bilinmeyen hata")
    for attempt in range(retries):
        try:
            if provider == "gemini":
                key = _require_key("GEMINI_API_KEY")
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
                out = _post_json(url, {"contents": [{"parts": [{"text": prompt}]}],
                                       "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}})
                return out["candidates"][0]["content"]["parts"][0]["text"]
            if provider == "openai":
                out = _post_json("https://api.openai.com/v1/chat/completions",
                                 {"model": model, "temperature": 0.2, "response_format": {"type": "json_object"},
                                  "messages": [{"role": "user", "content": prompt}]},
                                 {"Authorization": f"Bearer {_require_key('OPENAI_API_KEY')}"})
                return out["choices"][0]["message"]["content"]
            if provider == "ollama":
                host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
                out = _post_json(f"{host}/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                                          "format": "json", "options": {"temperature": 0.2}}, timeout=600)
                return out["response"]
            raise ValueError(f"Bilinmeyen saglayici: {provider}")
        except urllib.error.HTTPError as e:           # URLError'dan ONCE yakalanmali
            detail = e.read().decode("utf-8", "ignore")[:400]
            if e.code in RETRY_CODES:
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                wait = min(60, 15 * (attempt + 1)) if e.code == 429 else 2 ** attempt * 2
                print(f"  [BEKLE] HTTP {e.code}, {wait} sn sonra tekrar ({attempt + 1}/{retries})")
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} (kalici hata, tekrar denenmedi): {detail}\n"
                               f"Ipucu: 400/404 -> LLM_MODEL adi gecersiz olabilir; 401/403 -> API anahtari hatali/yetkisiz.") from e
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


def parse_llm_json(raw: str) -> Optional[Dict[str, Any]]:
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    for candidate in (raw, *re.findall(r"\{.*\}", raw, flags=re.S)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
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
        return "number_not_in_source"   # ozette kaynakta olmayan sayi = halusinasyon suphesi
    return None


# ----------------------------------------------------------------------------- gold split
def make_gold_split(labeled_path: str, gold_path: str, n: int, seed: int = 42) -> int:
    """Etiketli kayitlardan n tanesini gold_test.jsonl'e kopyalar (elle dogrulaman icin 'verified': false)."""
    if n <= 0 or os.path.exists(gold_path) or not os.path.exists(labeled_path):
        return 0
    records = [json.loads(l) for l in open(labeled_path, encoding="utf-8") if l.strip()]
    random.Random(seed).shuffle(records)
    with open(gold_path, "w", encoding="utf-8") as f:
        for r in records[:n]:
            f.write(json.dumps({**r, "verified": False}, ensure_ascii=False) + "\n")
    print(f"Gold set olusturuldu: {gold_path} ({min(n, len(records))} kayit). Elle dogrula, 'verified': true yap.")
    return min(n, len(records))


# ----------------------------------------------------------------------------- ana akis
def main(argv=None) -> Dict[str, int]:
    load_env()
    ap = argparse.ArgumentParser(description="LLM ile ozet + onemli cumle etiketleme")
    ap.add_argument("--input", default="data/custom/raw_news.csv")
    ap.add_argument("--output", default="data/custom/my_labeled_news.jsonl")
    ap.add_argument("--provider", default=None, help="gemini|openai|ollama|mock (varsayilan: LLM_PROVIDER ya da gemini)")
    ap.add_argument("--limit", type=int, default=0, help="en fazla N YENI haber etiketle (0 = hepsi)")
    ap.add_argument("--max-sentences", type=int, default=40)
    ap.add_argument("--min-sentences", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=None, help="istekler arasi bekleme (sn); varsayilan saglayiciya gore")
    ap.add_argument("--keep-unfaithful-numbers", action="store_true", help="kaynakta olmayan sayi iceren ozetleri de yaz")
    ap.add_argument("--gold-size", type=int, default=0, help="N kaydi data/custom/gold_test.jsonl'e ayir")
    ap.add_argument("--gold-path", default="data/custom/gold_test.jsonl")
    args = ap.parse_args(argv)

    prov = (args.provider or os.environ.get("LLM_PROVIDER", "gemini")).lower()
    sleep_s = args.sleep if args.sleep is not None else DEFAULT_SLEEP.get(prov, 1.0)
    print(f"Saglayici={prov} model={os.environ.get('LLM_MODEL') or DEFAULT_MODELS.get(prov, '-')} bekleme={sleep_s}s")
    done: Set[str] = set()
    if os.path.exists(args.output):
        done = {json.loads(l)["url"] for l in open(args.output, encoding="utf-8") if l.strip()}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    csv.field_size_limit(10 ** 9)
    stats = {"labeled": 0, "skipped_done": 0, "skipped_short": 0, "rejected": 0}
    with open(args.input, encoding="utf-8", newline="") as fin, open(args.output, "a", encoding="utf-8") as fout:
        for row in csv.DictReader(fin):
            if args.limit and stats["labeled"] >= args.limit:
                break
            if row["url"] in done:
                stats["skipped_done"] += 1
                continue
            sentences = split_sentences(row["text"])[: args.max_sentences]
            if len(sentences) < args.min_sentences:
                stats["skipped_short"] += 1
                continue
            raw = call_llm(build_prompt(row.get("title", ""), sentences), provider=args.provider)
            obj = parse_llm_json(raw)
            err = validate(obj, len(sentences), " ".join(sentences), check_numbers=not args.keep_unfaithful_numbers)
            if err:
                stats["rejected"] += 1
                print(f"  [RED:{err}] {row['url']}")
                continue
            ids = set(obj["selected_ids"])
            rec = {"source": row.get("source", ""), "url": row["url"], "title": row.get("title", ""), "text": row["text"],
                   "sentences": sentences, "labels": [1 if i in ids else 0 for i in range(len(sentences))],
                   "summary": obj["summary"].strip()}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            stats["labeled"] += 1
            print(f"[{stats['labeled']}] etiketlendi: {row.get('title', '')[:70]}")
            time.sleep(sleep_s)

    made = make_gold_split(args.output, args.gold_path, args.gold_size)
    print(f"Bitti: {stats} gold={made} -> {args.output}")
    return stats


if __name__ == "__main__":
    main()
