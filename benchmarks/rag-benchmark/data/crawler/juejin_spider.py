"""
Juejin (掘金) technical article crawler.

Fetches articles from juejin.cn by category, extracts title + content,
and saves as individual .md files.

Uses Juejin's public API endpoints — no Selenium required.
"""

import hashlib
import json
import os
import random
import time
import re
from typing import List, Dict, Optional
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


# Juejin API endpoints
JUJIN_FEED_API = "https://api.juejin.cn/recommend_api/v1/article/recommend_cate_feed"
JUJIN_ARTICLE_API = "https://api.juejin.cn/content_api/v1/article/detail"

# Category IDs for Juejin (tag_id → category name)
CATEGORY_MAP = {
    "frontend":     "6809637767543259149",   # 前端
    "backend":      "6809637769959178254",   # 后端
    "ai":           "6809637773939712008",   # AI/ML
    "cloud-native": "6809637776263217160",   # 云原生
    "database":     "6809637776024641544",   # 数据库
    "devops":       "6809637781453127688",   # DevOps
    "mobile":       "6809637771873239053",   # 移动开发
    "security":     "6809637771884216327",   # 安全
}

USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15",
]


class JuejinSpider:
    """Crawl technical articles from juejin.cn."""

    def __init__(
        self,
        output_dir: str,
        max_per_category: int = 300,
        delay_min: float = 1.0,
        delay_max: float = 3.0,
    ):
        self._output_dir = Path(output_dir)
        self._raw_dir = self._output_dir / "raw"
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._max_per_category = max_per_category
        self._delay_min = delay_min
        self._delay_max = delay_max
        self._session = requests.Session()
        self._metadata = []

    def _get_headers(self) -> Dict:
        return {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Origin": "https://juejin.cn",
            "Referer": "https://juejin.cn/",
        }

    def _rate_limit(self):
        time.sleep(random.uniform(self._delay_min, self._delay_max))

    def _get_article_list(self, category_tag_id: str, cursor: int = 0) -> List[Dict]:
        """Fetch a page of article summaries from a category feed."""
        payload = {
            "id_type": 2,           # 2 = article
            "cursor": str(cursor),
            "sort_type": 300,       # 300 = popular, 200 = latest
            "tag_ids": [category_tag_id],
        }
        try:
            resp = self._session.post(
                JUJIN_FEED_API,
                headers=self._get_headers(),
                json=payload,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("data", [])
        except Exception as e:
            print(f"  Error fetching article list at cursor={cursor}: {e}")
            return []

    def _get_article_detail(self, article_id: str) -> Optional[Dict]:
        """Fetch full article content by ID."""
        payload = {"article_id": article_id}
        try:
            resp = self._session.post(
                JUJIN_ARTICLE_API,
                headers=self._get_headers(),
                json=payload,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("data", {})
        except Exception as e:
            print(f"  Error fetching article {article_id}: {e}")
            return None

    def _sanitize_filename(self, title: str) -> str:
        """Create a safe filename from article title."""
        # Remove non-alphanumeric chars (keep Chinese)
        safe = re.sub(r'[^\w一-鿿\s-]', '', title)
        safe = re.sub(r'\s+', '_', safe.strip())
        # Limit length
        return safe[:80] or "untitled"

    def _extract_text_content(self, article_data: Dict) -> str:
        """
        Extract clean text from article content.
        Juejin stores content as HTML in article_info.content.
        """
        content = article_data.get("article_info", {}).get("content", "")
        if not content:
            return ""

        # Parse HTML and extract clean text
        soup = BeautifulSoup(content, "html.parser")

        # Remove code blocks — we keep them as they're important for tech articles
        # But strip excessive whitespace
        text = soup.get_text(separator="\n")

        # Clean up whitespace
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        return "\n".join(lines)

    def crawl(self, categories: List[str] = None) -> int:
        """
        Main crawl entry point.

        Args:
            categories: List of category keys. Defaults to all.

        Returns:
            Total number of articles saved.
        """
        if categories is None:
            categories = list(CATEGORY_MAP.keys())

        total_saved = 0
        seen_ids = set()

        for cat_key in categories:
            tag_id = CATEGORY_MAP.get(cat_key)
            if not tag_id:
                print(f"Unknown category: {cat_key}")
                continue

            print(f"\n=== Crawling category: {cat_key} (tag_id={tag_id}) ===")
            cursor = 0
            cat_count = 0
            consecutive_empties = 0

            while cat_count < self._max_per_category:
                articles = self._get_article_list(tag_id, cursor)

                if not articles:
                    consecutive_empties += 1
                    if consecutive_empties >= 5:
                        print(f"  Stopping (5 consecutive empty responses)")
                        break
                    cursor += 10
                    self._rate_limit()
                    continue

                consecutive_empties = 0

                for item in articles:
                    if cat_count >= self._max_per_category:
                        break

                    article_id = item.get("article_id", "")
                    if not article_id or article_id in seen_ids:
                        continue

                    seen_ids.add(article_id)

                    self._rate_limit()
                    detail = self._get_article_detail(article_id)
                    if not detail:
                        continue

                    article_info = detail.get("article_info", {})
                    title = article_info.get("title", "Untitled")
                    text = self._extract_text_content(detail)

                    if len(text) < 50:
                        # Skip very short/low-quality articles
                        continue

                    # Save as .md file
                    filename = f"juejin_{cat_key}_{article_id}_{self._sanitize_filename(title)}.md"
                    filepath = self._raw_dir / filename

                    with open(filepath, "w", encoding="utf-8") as f:
                        f.write(f"# {title}\n\n")
                        f.write(text)

                    # Record metadata
                    self._metadata.append({
                        "id": article_id,
                        "doc_id": f"juejin_{article_id}",
                        "source": "juejin",
                        "category": cat_key,
                        "title": title,
                        "filename": filename,
                        "url": f"https://juejin.cn/post/{article_id}",
                        "word_count": len(text),
                    })

                    cat_count += 1
                    total_saved += 1

                    if total_saved % 50 == 0:
                        print(f"  Progress: {total_saved} articles saved...")

                cursor += 10

            print(f"  Category '{cat_key}': {cat_count} articles saved")

        # Save metadata
        meta_path = self._output_dir / "metadata.jsonl"
        with open(meta_path, "w", encoding="utf-8") as f:
            for m in self._metadata:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

        print(f"\n=== Crawl complete: {total_saved} articles saved ===")
        print(f"Metadata saved to {meta_path}")
        return total_saved


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Crawl Juejin technical articles")
    parser.add_argument("--output", default="./data", help="Output directory")
    parser.add_argument("--max-per-category", type=int, default=300, help="Max articles per category")
    parser.add_argument("--categories", nargs="+", default=None, help="Categories to crawl")

    args = parser.parse_args()

    spider = JuejinSpider(
        output_dir=args.output,
        max_per_category=args.max_per_category,
    )

    count = spider.crawl(categories=args.categories)
    print(f"\nDone! {count} articles saved.")
