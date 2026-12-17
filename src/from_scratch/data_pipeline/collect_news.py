"""
AŞAMA 1a — RSS'ten Turkce haber toplama.

Kullanim (proje kokunden):
    python -m src.from_scratch.data_pipeline.collect_news --max-per-feed 40
    python -m src.from_scratch.data_pipeline.collect_news --feeds-file my_feeds.txt   # her satir: kaynak|kategori|rss_url

Gereken paketler: pip install feedparser trafilatura
Cikti: data/custom/raw_news.csv  (source,url,title,text,word_count) — tekrar calistirinca eski URL'ler atlanir, ustune eklenir.
NOT: RSS adresleri zamanla degisebilir; calismayan feed atlanir ve raporlanir. --feeds-file ile kendi listeni ver.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import time
from typing import Dict, List, Set, Tuple
from urllib.parse import urlsplit, urlunsplit

DEFAULT_FEEDS: List[Tuple[str, str, str]] = [
    ("trthaber", "gundem", "https://www.trthaber.com/sondakika_articles.rss"),
    ("trthaber", "ekonomi", "https://www.trthaber.com/ekonomi_articles.rss"),
    ("trthaber", "bilim_teknoloji", "https://www.trthaber.com/bilim_teknoloji_articles.rss"),
    ("bbc_turkce", "gundem", "https://feeds.bbci.co.uk/turkce/rss.xml"),
    ("ntv", "gundem", "https://www.ntv.com.tr/gundem.rss"),
    ("ntv", "ekonomi", "https://www.ntv.com.tr/ekonomi.rss"),
    ("ntv", "teknoloji", "https://www.ntv.com.tr/teknoloji.rss"),
]
FIELDS = ["source", "url", "title", "text", "word_count"]

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_BOILERPLATE = re.compile(
    r"(abone ol|bültene|tıklay|reklam|©|tüm hakları|ilgili haber|paylaş|yorum yap|devamını oku|"
    r"whatsapp|twitter|facebook|instagram|telegram|google haberler|takip et|çerez|cookie|"
    r"son dakika gelişmeleri|haberin devamı|fotoğraf:|foto:|kaynak:|editör)", re.I)


def normalize_url(url: str) -> str:
    p = urlsplit(url.strip())
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), "", ""))


def clean_article_text(text: str) -> str:
    """Menu / reklam / paylasim satirlarini ve kisa basliksi satirlari atar, bosluklari duzeltir."""
    kept: List[str] = []
    for line in (text or "").splitlines():
        line = _EMAIL_RE.sub(" ", _URL_RE.sub(" ", line))
        line = re.sub(r"\s+", " ", line).strip()
        if not line or _BOILERPLATE.search(line):
            continue
        if len(line.split()) < 4 and not re.search(r"[.!?…\"”]$", line):
            continue  # menu ogesi / ara baslik
        kept.append(line)
    return re.sub(r"\s+", " ", " ".join(kept)).strip()


def load_seen(path: str) -> Tuple[Set[str], Set[str]]:
    urls, hashes = set(), set()
    if os.path.exists(path):
        csv.field_size_limit(10 ** 9)
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                urls.add(normalize_url(row["url"]))
                hashes.add(hashlib.md5(row["text"].encode("utf-8")).hexdigest())
    return urls, hashes


def read_feeds_file(path: str) -> List[Tuple[str, str, str]]:
    feeds = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                src, cat, url = [x.strip() for x in line.split("|", 2)]
                feeds.append((src, cat, url))
    return feeds


def main(argv=None) -> Dict[str, int]:
    ap = argparse.ArgumentParser(description="RSS'ten Turkce haber toplama")
    ap.add_argument("--out", default="data/custom/raw_news.csv")
    ap.add_argument("--max-per-feed", type=int, default=40)
    ap.add_argument("--min-words", type=int, default=80)
    ap.add_argument("--sleep", type=float, default=0.5, help="istekler arasi bekleme (sn)")
    ap.add_argument("--feeds-file", default=None, help="kaynak|kategori|rss_url satirlari")
    args = ap.parse_args(argv)

    try:
        import feedparser
        import trafilatura
    except ImportError as e:  # pragma: no cover
        raise SystemExit(f"Eksik paket ({e.name}). Kur: pip install feedparser trafilatura")

    feeds = read_feeds_file(args.feeds_file) if args.feeds_file else DEFAULT_FEEDS
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seen_urls, seen_hashes = load_seen(args.out)
    new_file = not os.path.exists(args.out)
    stats = {"added": 0, "dup": 0, "short": 0, "failed": 0, "feeds_failed": 0}

    with open(args.out, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for source, cat, feed_url in feeds:
            feed = feedparser.parse(feed_url)
            entries = feed.entries[: args.max_per_feed]
            if not entries:
                print(f"[UYARI] feed bos/erisilemedi: {source}/{cat} {feed_url}")
                stats["feeds_failed"] += 1
                continue
            print(f"[{source}/{cat}] {len(entries)} haber linki")
            for e in entries:
                link = getattr(e, "link", "")
                key = normalize_url(link) if link else ""
                if not key or key in seen_urls:
                    stats["dup"] += 1
                    continue
                time.sleep(args.sleep)
                try:
                    html = trafilatura.fetch_url(link)
                    raw = trafilatura.extract(html, include_comments=False, include_tables=False,
                                              favor_precision=True) if html else None
                except Exception as ex:  # ag / ayristirma hatasi: sonraki habere gec
                    print(f"  [HATA] {link}: {ex}")
                    stats["failed"] += 1
                    continue
                text = clean_article_text(raw or "")
                words = len(text.split())
                digest = hashlib.md5(text.encode("utf-8")).hexdigest()
                if words < args.min_words:
                    stats["short"] += 1
                    continue
                if digest in seen_hashes:
                    stats["dup"] += 1
                    continue
                writer.writerow({"source": f"{source}/{cat}", "url": link, "title": getattr(e, "title", "").strip(),
                                 "text": text, "word_count": words})
                f.flush()
                seen_urls.add(key); seen_hashes.add(digest)
                stats["added"] += 1
    print(f"Bitti: {stats} -> {args.out}")
    return stats


if __name__ == "__main__":
    main()
