r'''
python zacklink.py \
  --start 2024-10-01 --end 2025-09-30 \
  --pages 1 11 \
  --group 59 \
  --out {file name}.csv

  page is adjustable according to the date.
  group is fixed.
  start end is adjustable for date.
'''
import argparse
import csv
import re
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser
from datetime import date

BASE = "https://www.zacks.com"
ARCHIVE = BASE + "/blog/archive.php?page={page}&g={group}"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")

# Condition to filter only "Stock Market News": Title/text or slug contains the phrase
def is_stock_market_news(anchor_text: str, href: str) -> bool:
    t = (anchor_text or "").strip().lower()
    u = (href or "").lower()
    if "stock market news" in t or "stock-market-news" in u:
        return True
    return False

# Keep only Zacks article links (remove noise)
def is_zacks_article(href: str) -> bool:
    if not href:
        return False
    p = urlparse(href)
    if p.scheme in ("http", "https"):
        if "zacks.com" not in p.netloc:
            return False
        path = p.path or ""
    else:  # Relative path
        path = href
    return path.startswith("/stock/news/") or path.startswith("/commentary/") or path.startswith("/articles/")

DATE_REGEXPS = [
    r"[A-Z][a-z]+ \d{1,2}, \d{4}",   # August 26, 2025
    r"\d{4}-\d{1,2}-\d{1,2}",        # 2025-08-26
    r"\d{1,2}/\d{1,2}/\d{4}",        # 08/26/2025
]

def find_date_near_anchor(a) -> str | None:
    """Find date text near anchor (parent/ancestor area) in archive page and return ISO date."""
    def try_parse(text: str) -> str | None:
        if not text:
            return None
        for rgx in DATE_REGEXPS:
            m = re.search(rgx, text)
            if m:
                try:
                    return dtparser.parse(m.group(0), fuzzy=True).date().isoformat()
                except Exception:
                    pass
        return None

    # 1) Find first in the same container
    for parent_depth in range(0, 4):
        node = a
        for _ in range(parent_depth):
            if node and node.parent:
                node = node.parent
        if not node:
            continue
        # Prioritize common class names
        for sel in [".date", ".timestamp", ".meta", ".byline"]:
            el = node.select_one(sel)
            if el:
                d = try_parse(el.get_text(" ", strip=True))
                if d:
                    return d
        # Scan surrounding text
        text = node.get_text(" ", strip=True)[:2000]
        d = try_parse(text)
        if d:
            return d
    return None

def fetch(url: str) -> str:
    r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=30)
    r.raise_for_status()
    # Encoding correction
    if not r.encoding or r.encoding.lower() == "iso-8859-1":
        r.encoding = r.apparent_encoding
    return r.text

def main():
    ap = argparse.ArgumentParser(description="Collect 'Stock Market News' links from Zacks archive within a date range.")
    ap.add_argument("--start", required=True, help="YYYY-MM-DD (inclusive)")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD (inclusive)")
    ap.add_argument("--pages", nargs=2, type=int, metavar=("START_PAGE","END_PAGE"), default=[1, 11])
    ap.add_argument("--group", type=int, default=59)
    ap.add_argument("--out", default="stock_market_news.csv")
    args = ap.parse_args()

    start_d = dtparser.parse(args.start).date()
    end_d = dtparser.parse(args.end).date()

    rows = []
    seen = set()

    for page in range(args.pages[0], args.pages[1] + 1):
        url = ARCHIVE.format(page=page, group=args.group)
        html = fetch(url)
        soup = BeautifulSoup(html, "lxml")

        for a in soup.select("a[href]"):
            href = a.get("href", "").strip()
            text = a.get_text(" ", strip=True)

            if not href:
                continue
            if not is_zacks_article(href):
                continue
            abs_url = urljoin(BASE, href)

            if not is_stock_market_news(text, abs_url):
                continue

            # Find date (in archive page)
            d_iso = find_date_near_anchor(a)

            # If date is not found, exclude (filter failed) — expand if needed: access article page and parse date
            if not d_iso:
                continue

            d_obj = dtparser.parse(d_iso).date()
            if start_d <= d_obj <= end_d:
                key = (d_iso, abs_url)
                if key in seen:
                    continue
                seen.add(key)
                title = text or ""
                rows.append((d_iso, title, abs_url))

    # Date descending, title alphabetical
    rows.sort(key=lambda x: (x[0], x[1].lower()), reverse=True)

    # Save
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "title", "url"])
        w.writerows(rows)

    print(f"Saved {len(rows)} rows -> {args.out}")

if __name__ == "__main__":
    main()
