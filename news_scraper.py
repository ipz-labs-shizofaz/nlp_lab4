import dataclasses
import json
import os
import re
import time
from datetime import datetime
from typing import List, Optional

import requests
from bs4 import BeautifulSoup

from settings import (
    BBC_RSS_URL,
    DATA_DIR,
    HEADERS,
    NEWS_JSON,
    REQUEST_TIMEOUT_SEC,
    SCRAPE_DELAY_SEC,
)


@dataclasses.dataclass(frozen=True)
class NewsItem:
    source: str
    date: str
    title: str
    text: str
    url: Optional[str] = None


def fetch(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT_SEC)
    r.raise_for_status()
    return r.text


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def parse_rss(xml: str) -> List[NewsItem]:
    soup = BeautifulSoup(xml, "lxml-xml")
    items: List[NewsItem] = []

    for item in soup.find_all("item"):
        title_tag = item.find("title")
        desc_tag = item.find("description")
        link_tag = item.find("link")
        pub_tag = item.find("pubDate")

        title = normalize_ws(title_tag.get_text()) if title_tag else ""
        text = normalize_ws(desc_tag.get_text()) if desc_tag else ""
        url = normalize_ws(link_tag.get_text()) if link_tag else None

        date_str = ""
        if pub_tag:
            try:
                dt = datetime.strptime(
                    pub_tag.get_text().strip(), "%a, %d %b %Y %H:%M:%S %Z"
                )
                date_str = dt.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                date_str = normalize_ws(pub_tag.get_text())

        if not title:
            continue

        items.append(
            NewsItem(
                source="bbc",
                date=date_str,
                title=title,
                text=text,
                url=url,
            )
        )

    # deduplicate by title
    seen = {}
    for it in items:
        seen.setdefault(it.title, it)
    return list(seen.values())


def scrape_news() -> List[NewsItem]:
    print(f"[INFO] Fetching BBC News RSS: {BBC_RSS_URL}")
    xml = fetch(BBC_RSS_URL)
    items = parse_rss(xml)
    print(f"[INFO] Parsed {len(items)} articles from RSS")

    # Fetch full article body for every item
    enriched = []
    for i, it in enumerate(items):
        if it.url:
            try:
                html = fetch(it.url)
                soup = BeautifulSoup(html, "lxml")
                paragraphs = soup.select("article p")
                # Filter out short boilerplate paragraphs (nav, promo text)
                clean_ps = []
                for p in paragraphs:
                    txt = normalize_ws(p.get_text())
                    if len(txt) > 40 and not txt.startswith(
                        ("Follow", "Listen to", "Get ", "Subscribe")
                    ):
                        clean_ps.append(txt)
                body = " ".join(clean_ps)
                if body:
                    it = dataclasses.replace(it, text=body)
                print(
                    f"  [{i + 1}/{len(items)}] {it.title[:60]}... ({len(it.text)} chars)"
                )
            except Exception as e:
                print(f"  [{i + 1}/{len(items)}] WARN: {e}")
            time.sleep(SCRAPE_DELAY_SEC)
        enriched.append(it)

    enriched.sort(key=lambda x: x.date, reverse=True)
    return enriched


def save(items: List[NewsItem], out_dir: str) -> None:
    # Save articles as JSON
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, NEWS_JSON)
    data = [dataclasses.asdict(x) for x in items]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved {len(items)} articles to {path}")


def main() -> None:
    items = scrape_news()
    save(items, DATA_DIR)


if __name__ == "__main__":
    main()
