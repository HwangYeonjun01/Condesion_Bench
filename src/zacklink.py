'''
python zacklink.py \            
  --start 2024-10-01 --end 2025-08-25 \
  --pages 1 11 \
  --group 59 \
  --out {원하는 파일명}.csv

  page는 날짜에 맞춰 넉넉하게 바꾸시면 됩니다.
  group은 고정입니다.
  start end로 날짜 조정 가능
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

# "Stock Market News"만 추리기 위한 조건: 제목/텍스트 또는 슬러그에 해당 문구 포함
def is_stock_market_news(anchor_text: str, href: str) -> bool:
    t = (anchor_text or "").strip().lower()
    u = (href or "").lower()
    if "stock market news" in t or "stock-market-news" in u:
        return True
    return False

# Zacks 기사 링크만 남기기(노이즈 제거)
def is_zacks_article(href: str) -> bool:
    if not href:
        return False
    p = urlparse(href)
    if p.scheme in ("http", "https"):
        if "zacks.com" not in p.netloc:
            return False
        path = p.path or ""
    else:  # 상대경로
        path = href
    return path.startswith("/stock/news/") or path.startswith("/commentary/") or path.startswith("/articles/")

DATE_REGEXPS = [
    r"[A-Z][a-z]+ \d{1,2}, \d{4}",   # August 26, 2025
    r"\d{4}-\d{1,2}-\d{1,2}",        # 2025-08-26
    r"\d{1,2}/\d{1,2}/\d{4}",        # 08/26/2025
]

def find_date_near_anchor(a) -> str | None:
    """아카이브 페이지에서 앵커 주변(부모/조상 영역)에서 날짜 텍스트를 찾아 ISO 날짜 반환."""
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

    # 1) 같은 컨테이너 내부에서 먼저 찾기
    for parent_depth in range(0, 4):
        node = a
        for _ in range(parent_depth):
            if node and node.parent:
                node = node.parent
        if not node:
            continue
        # 흔한 클래스명 우선
        for sel in [".date", ".timestamp", ".meta", ".byline"]:
            el = node.select_one(sel)
            if el:
                d = try_parse(el.get_text(" ", strip=True))
                if d:
                    return d
        # 주변 텍스트 스캔
        text = node.get_text(" ", strip=True)[:2000]
        d = try_parse(text)
        if d:
            return d
    return None

def fetch(url: str) -> str:
    r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=30)
    r.raise_for_status()
    # 인코딩 보정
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

            # 날짜 찾기 (아카이브 페이지 내에서)
            d_iso = find_date_near_anchor(a)

            # 날짜가 없으면 제외(필터 못 함) — 필요시 확장: 기사 페이지 접속하여 날짜 파싱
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

    # 날짜 내림차순, 제목 알파벳
    rows.sort(key=lambda x: (x[0], x[1].lower()), reverse=True)

    # 저장
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "title", "url"])
        w.writerows(rows)

    print(f"Saved {len(rows)} rows -> {args.out}")

if __name__ == "__main__":
    main()