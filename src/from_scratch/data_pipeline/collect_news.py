"""
AŞAMA 1a — Genis kapsamli RSS'ten Turkce haber toplama (~1500+ haber hedefi).

Kullanim (proje kokunden):
    python -m src.from_scratch.data_pipeline.collect_news --target-total 1600 --max-per-feed 60
    python -m src.from_scratch.data_pipeline.collect_news --feeds-file my_feeds.txt

Gereken paketler: pip install feedparser trafilatura
Cikti: data/custom/raw_news.csv  (source,url,title,text,word_count) — tekrar calistirinca eski URL'ler atlanir, ustune eklenir.
Siteleri yormamak icin AYNI DOMAIN istekleri arasinda en az `--sleep` (varsayilan 0.5 sn) beklenir;
farkli haber siteleri ise paralel indirilebilir (`--workers`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import os
import re
import socket
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit, urlunsplit

# 10+ farkli yayindan ~60 kategori RSS akisi (ulasilamayanlar otomatik atlanir)
DEFAULT_FEEDS: List[Tuple[str, str, str]] = [
    # TRT Haber
    ("trthaber", "sondakika", "https://www.trthaber.com/sondakika_articles.rss"),
    ("trthaber", "gundem", "https://www.trthaber.com/gundem_articles.rss"),
    ("trthaber", "turkiye", "https://www.trthaber.com/turkiye_articles.rss"),
    ("trthaber", "dunya", "https://www.trthaber.com/dunya_articles.rss"),
    ("trthaber", "ekonomi", "https://www.trthaber.com/ekonomi_articles.rss"),
    ("trthaber", "bilim_teknoloji", "https://www.trthaber.com/bilim_teknoloji_articles.rss"),
    ("trthaber", "egitim", "https://www.trthaber.com/egitim_articles.rss"),
    ("trthaber", "saglik", "https://www.trthaber.com/saglik_articles.rss"),
    ("trthaber", "kultur_sanat", "https://www.trthaber.com/kultur_sanat_articles.rss"),
    ("trthaber", "yasam", "https://www.trthaber.com/yasam_articles.rss"),
    ("trthaber", "spor", "https://www.trthaber.com/spor_articles.rss"),
    ("trthaber", "ozel", "https://www.trthaber.com/ozel_haberler_articles.rss"),
    # Anadolu Ajansi (AA)
    ("aa", "guncel", "https://www.aa.com.tr/tr/rss/default?cat=guncel"),
    ("aa", "ekonomi", "https://www.aa.com.tr/tr/rss/default?cat=ekonomi"),
    ("aa", "bilim_teknoloji", "https://www.aa.com.tr/tr/rss/default?cat=bilim-teknoloji"),
    ("aa", "dunya", "https://www.aa.com.tr/tr/rss/default?cat=dunya"),
    ("aa", "egitim", "https://www.aa.com.tr/tr/rss/default?cat=egitim"),
    ("aa", "saglik", "https://www.aa.com.tr/tr/rss/default?cat=saglik"),
    ("aa", "kultur_sanat", "https://www.aa.com.tr/tr/rss/default?cat=kultur-sanat"),
    ("aa", "analiz", "https://www.aa.com.tr/tr/rss/default?cat=analiz"),
    ("aa", "politika", "https://www.aa.com.tr/tr/rss/default?cat=politika"),
    # BBC Turkce & Euronews
    ("bbc_turkce", "gundem", "https://feeds.bbci.co.uk/turkce/rss.xml"),
    ("euronews_tr", "haber", "https://tr.euronews.com/rss?format=mrss&level=theme&name=news"),
    # NTV
    ("ntv", "sondakika", "https://www.ntv.com.tr/son-dakika.rss"),
    ("ntv", "gundem", "https://www.ntv.com.tr/gundem.rss"),
    ("ntv", "turkiye", "https://www.ntv.com.tr/turkiye.rss"),
    ("ntv", "dunya", "https://www.ntv.com.tr/dunya.rss"),
    ("ntv", "ekonomi", "https://www.ntv.com.tr/ekonomi.rss"),
    ("ntv", "ntvpara", "https://www.ntv.com.tr/ntvpara.rss"),
    ("ntv", "teknoloji", "https://www.ntv.com.tr/teknoloji.rss"),
    ("ntv", "saglik", "https://www.ntv.com.tr/saglik.rss"),
    ("ntv", "egitim", "https://www.ntv.com.tr/egitim.rss"),
    ("ntv", "sanat", "https://www.ntv.com.tr/sanat.rss"),
    ("ntv", "otomobil", "https://www.ntv.com.tr/otomobil.rss"),
    ("ntv", "yasam", "https://www.ntv.com.tr/yasam.rss"),
    # CNN Turk
    ("cnnturk", "gundem", "https://www.cnnturk.com/feed/rss/all/news"),
    ("cnnturk", "turkiye", "https://www.cnnturk.com/feed/rss/turkiye/news"),
    ("cnnturk", "dunya", "https://www.cnnturk.com/feed/rss/dunya/news"),
    ("cnnturk", "ekonomi", "https://www.cnnturk.com/feed/rss/ekonomi/news"),
    ("cnnturk", "bilim_teknoloji", "https://www.cnnturk.com/feed/rss/bilim-teknoloji/news"),
    ("cnnturk", "saglik", "https://www.cnnturk.com/feed/rss/saglik/news"),
    ("cnnturk", "egitim", "https://www.cnnturk.com/feed/rss/egitim/news"),
    ("cnnturk", "kultur_sanat", "https://www.cnnturk.com/feed/rss/kultur-sanat/news"),
    # Cumhuriyet
    ("cumhuriyet", "sondakika", "https://www.cumhuriyet.com.tr/rss/son_dakika.xml"),
    ("cumhuriyet", "turkiye", "https://www.cumhuriyet.com.tr/rss/turkiye.xml"),
    ("cumhuriyet", "dunya", "https://www.cumhuriyet.com.tr/rss/dunya.xml"),
    ("cumhuriyet", "ekonomi", "https://www.cumhuriyet.com.tr/rss/ekonomi.xml"),
    ("cumhuriyet", "bilim_teknoloji", "https://www.cumhuriyet.com.tr/rss/bilim_teknoloji.xml"),
    ("cumhuriyet", "egitim", "https://www.cumhuriyet.com.tr/rss/egitim.xml"),
    ("cumhuriyet", "saglik", "https://www.cumhuriyet.com.tr/rss/saglik.xml"),
    # Haberturk
    ("haberturk", "gundem", "https://www.haberturk.com/rss/gundem.xml"),
    ("haberturk", "ekonomi", "https://www.haberturk.com/rss/ekonomi.xml"),
    ("haberturk", "dunya", "https://www.haberturk.com/rss/dunya.xml"),
    ("haberturk", "teknoloji", "https://www.haberturk.com/rss/teknoloji.xml"),
    ("haberturk", "saglik", "https://www.haberturk.com/rss/saglik.xml"),
    # Hurriyet / Milliyet / Sabah / T24 / Teknoloji siteleri
    ("hurriyet", "gundem", "https://www.hurriyet.com.tr/rss/gundem"),
    ("hurriyet", "ekonomi", "https://www.hurriyet.com.tr/rss/ekonomi"),
    ("hurriyet", "teknoloji", "https://www.hurriyet.com.tr/rss/teknoloji"),
    ("hurriyet", "dunya", "https://www.hurriyet.com.tr/rss/dunya"),
    ("milliyet", "gundem", "https://www.milliyet.com.tr/rss/rssnew/gundemrss.xml"),
    ("milliyet", "ekonomi", "https://www.milliyet.com.tr/rss/rssnew/ekonomirss.xml"),
    ("milliyet", "teknoloji", "https://www.milliyet.com.tr/rss/rssnew/teknolojirss.xml"),
    ("sabah", "gundem", "https://www.sabah.com.tr/rss/gundem.xml"),
    ("sabah", "ekonomi", "https://www.sabah.com.tr/rss/ekonomi.xml"),
    ("sabah", "teknoloji", "https://www.sabah.com.tr/rss/teknoloji.xml"),
    ("t24", "gundem", "https://t24.com.tr/rss"),
    ("t24", "ekonomi", "https://t24.com.tr/rss/haber/ekonomi"),
    ("t24", "bilim_teknoloji", "https://t24.com.tr/rss/haber/bilim-teknoloji"),
    ("t24", "dunya", "https://t24.com.tr/rss/haber/dunya"),
    ("donanimhaber", "teknoloji", "https://www.donanimhaber.com/rss/tum/"),
    ("shiftdelete", "teknoloji", "https://shiftdelete.net/feed"),
    ("webtekno", "teknoloji", "https://www.webtekno.com/rss.xml"),
    ("ensonhaber", "gundem", "https://www.ensonhaber.com/rss/ensonhaber.xml"),
    ("ensonhaber", "ekonomi", "https://www.ensonhaber.com/rss/ekonomi.xml"),
    ("ensonhaber", "teknoloji", "https://www.ensonhaber.com/rss/teknoloji.xml"),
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
            continue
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


class DomainThrottle:
    """Ayni domain'e yapilan istekler arasinda en az min_interval saniye bekler (siteleri yormaz)."""

    def __init__(self, min_interval: float = 0.5) -> None:
        self.min_interval = min_interval
        self._locks: Dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._last: Dict[str, float] = defaultdict(float)
        self._guard = threading.Lock()

    def wait(self, url: str) -> None:
        host = urlsplit(url).netloc.lower()
        with self._guard:
            lock = self._locks[host]
        with lock:
            gap = self.min_interval - (time.monotonic() - self._last[host])
            if gap > 0:
                time.sleep(gap)
            self._last[host] = time.monotonic()


def main(argv=None) -> Dict[str, int]:
    ap = argparse.ArgumentParser(description="Genis kapsamli RSS'ten Turkce haber toplama")
    ap.add_argument("--out", default="data/custom/raw_news.csv")
    ap.add_argument("--max-per-feed", type=int, default=60)
    ap.add_argument("--target-total", type=int, default=1650, help="CSV'deki toplam haber bu sayiya ulasinca dur (0=sinirsiz)")
    ap.add_argument("--min-words", type=int, default=80)
    ap.add_argument("--sleep", type=float, default=0.5, help="ayni siteye istekler arasi min bekleme (sn)")
    ap.add_argument("--workers", type=int, default=8, help="farkli siteler arasi eszamanli indirme iscisi")
    ap.add_argument("--feeds-file", default=None, help="kaynak|kategori|rss_url satirlari")
    args = ap.parse_args(argv)

    try:
        import feedparser
        import trafilatura
    except ImportError as e:  # pragma: no cover
        raise SystemExit(f"Eksik paket ({e.name}). Kur: pip install feedparser trafilatura")

    socket.setdefaulttimeout(12)
    feeds = read_feeds_file(args.feeds_file) if args.feeds_file else DEFAULT_FEEDS
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seen_urls, seen_hashes = load_seen(args.out)
    existing_count = len(seen_urls)
    new_file = not os.path.exists(args.out)
    stats = {"existing": existing_count, "added": 0, "dup": 0, "short": 0, "failed": 0, "feeds_ok": 0, "feeds_failed": 0}

    if args.target_total and existing_count >= args.target_total:
        print(f"Zaten {existing_count} haber mevcut (hedef={args.target_total}). Yeni indirme yapilmadi.")
        return stats

    # 1) Tum RSS akislarindan aday linkleri topla (farkli siteleri sirayla karistir ki domain kilidi beklemesin)
    print(f"{len(feeds)} RSS kaynagi taraniyor (mevcut={existing_count}, hedef={args.target_total or 'tumu'})...")
    per_feed_candidates: List[List[Tuple[str, str, str]]] = []
    for source, cat, feed_url in feeds:
        try:
            feed = feedparser.parse(feed_url)
            entries = getattr(feed, "entries", [])[: args.max_per_feed]
        except Exception:
            entries = []
        if not entries:
            stats["feeds_failed"] += 1
            continue
        stats["feeds_ok"] += 1
        bucket: List[Tuple[str, str, str]] = []
        for e in entries:
            link = getattr(e, "link", "").strip()
            key = normalize_url(link) if link else ""
            if not key or key in seen_urls:
                stats["dup"] += 1
                continue
            seen_urls.add(key)
            bucket.append((f"{source}/{cat}", link, getattr(e, "title", "").strip()))
        if bucket:
            per_feed_candidates.append(bucket)

    # Round-robin sirala: art arda farkli siteler gelsin
    candidates: List[Tuple[str, str, str]] = []
    max_len = max((len(b) for b in per_feed_candidates), default=0)
    for idx in range(max_len):
        for b in per_feed_candidates:
            if idx < len(b):
                candidates.append(b[idx])
    print(f"Aktif RSS: {stats['feeds_ok']}/{len(feeds)} | Aday yeni haber linki: {len(candidates)}")

    throttle = DomainThrottle(args.sleep)
    stop_flag = threading.Event()

    def fetch_one(item: Tuple[str, str, str]) -> Tuple[str, Optional[dict]]:
        if stop_flag.is_set():
            return ("stopped", None)
        src_cat, link, title = item
        throttle.wait(link)
        if stop_flag.is_set():
            return ("stopped", None)
        try:
            html = trafilatura.fetch_url(link)
            raw = trafilatura.extract(
                html, include_comments=False, include_tables=False, favor_precision=True
            ) if html else None
        except Exception:
            return ("failed", None)
        text = clean_article_text(raw or "")
        words = len(text.split())
        if words < args.min_words:
            return ("short", None)
        return ("ok", {"source": src_cat, "url": link, "title": title, "text": text, "word_count": words})

    with open(args.out, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(fetch_one, c) for c in candidates]
            for fut in concurrent.futures.as_completed(futures):
                status, row = fut.result()
                if status == "stopped":
                    continue
                if status == "failed":
                    stats["failed"] += 1
                    continue
                if status == "short":
                    stats["short"] += 1
                    continue
                digest = hashlib.md5(row["text"].encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    stats["dup"] += 1
                    continue
                seen_hashes.add(digest)
                writer.writerow(row)
                stats["added"] += 1
                total_now = existing_count + stats["added"]
                if stats["added"] % 100 == 0:
                    f.flush()
                    print(f"  -> {total_now} temiz haber tamamlandi (+{stats['added']} yeni)...")
                if args.target_total and total_now >= args.target_total:
                    stop_flag.set()
                    break
        f.flush()

    print(f"Bitti: toplam={existing_count + stats['added']} | {stats} -> {args.out}")
    return stats


if __name__ == "__main__":
    main()
