"""
Alternate article sources for when Juejin alone isn't enough.

Supported sources:
- CSDN (csdn.net)
- SegmentFault / 思否 (segmentfault.com)
- 博客园 / cnblogs (cnblogs.com)
"""

import json
import os
import random
import re
import time
from typing import List, Dict, Optional
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
]


class CSDNSpider:
    """Crawl articles from CSDN blog."""

    def __init__(self, output_dir: str, delay_min: float = 1.0, delay_max: float = 3.0):
        self._raw_dir = Path(output_dir) / "raw"
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._delay_min = delay_min
        self._delay_max = delay_max
        self._session = requests.Session()
        self._metadata = []

    def _rate_limit(self):
        time.sleep(random.uniform(self._delay_min, self._delay_max))

    def crawl_category(self, category_name: str, max_articles: int = 200) -> int:
        """
        Crawl CSDN articles in a topic.

        CSDN has topic pages: https://www.csdn.net/{category_name}
        We iterate through article links found on topic pages.
        """
        print(f"\n=== CSDN: crawling category '{category_name}' ===")
        count = 0

        # CSDN topic feeds use /nav/{area}
        areas = {
            "frontend": "web",
            "backend": "back",
            "ai": "ai",
            "cloud-native": "cloud",
            "database": "database",
            "devops": "dev",
            "mobile": "mobile",
            "security": "security",
        }
        area = areas.get(category_name, "back")
        base_url = f"https://www.csdn.net/api/articles?type=more&category={area}"

        for page in range(1, 50):
            if count >= max_articles:
                break

            try:
                resp = self._session.get(
                    f"{base_url}&page={page}",
                    headers={"User-Agent": random.choice(USER_AGENTS)},
                    timeout=15,
                )
                data = resp.json()
                articles = data.get("data", [])
                if not articles:
                    break

                for article in articles:
                    if count >= max_articles:
                        break

                    url = article.get("url", "")
                    title = article.get("title", "")
                    if not url or not title:
                        continue

                    self._rate_limit()
                    saved = self._save_article(url, title, category_name)
                    if saved:
                        count += 1

            except Exception as e:
                print(f"  CSDN page {page} error: {e}")
                break

        print(f"  CSDN '{category_name}': {count} articles")
        return count

    def _sanitize_filename(self, title: str) -> str:
        safe = re.sub(r'[^\w一-鿟\s-]', '', title)
        safe = re.sub(r'\s+', '_', safe.strip())
        return safe[:60] or "untitled"

    def _save_article(self, url: str, title: str, category: str) -> bool:
        """Fetch a single article page and save as markdown."""
        try:
            resp = self._session.get(
                url,
                headers={"User-Agent": random.choice(USER_AGENTS)},
                timeout=15,
            )
            resp.encoding = "utf-8"
            soup = BeautifulSoup(resp.text, "html.parser")

            # CSDN article content is in <article> or #content_views
            content_div = soup.select_one("article") or soup.select_one("#content_views")
            if not content_div:
                return False

            text = content_div.get_text(separator="\n")
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            clean_text = "\n".join(lines)

            if len(clean_text) < 50:
                return False

            doc_id = f"csdn_{hash(url) % 10**10}"
            filename = f"csdn_{category}_{self._sanitize_filename(title)}_{doc_id[-8:]}.md"

            with open(self._raw_dir / filename, "w", encoding="utf-8") as f:
                f.write(f"# {title}\n\n{clean_text}")

            self._metadata.append({
                "doc_id": doc_id,
                "source": "csdn",
                "category": category,
                "title": title,
                "filename": filename,
                "url": url,
                "word_count": len(clean_text),
            })
            return True

        except Exception as e:
            return False


class SegmentFaultSpider:
    """Crawl articles from segmentfault.com."""

    def __init__(self, output_dir: str, delay_min: float = 1.0, delay_max: float = 3.0):
        self._raw_dir = Path(output_dir) / "raw"
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._delay_min = delay_min
        self._delay_max = delay_max
        self._session = requests.Session()
        self._metadata = []

    def _rate_limit(self):
        time.sleep(random.uniform(self._delay_min, self._delay_max))

    def crawl_category(self, category_name: str, max_articles: int = 200) -> int:
        """SegmentFault uses tag-based article lists."""
        print(f"\n=== SegmentFault: crawling '{category_name}' ===")

        # Map to SF tag names
        sf_tags = {
            "frontend": "前端",
            "backend": "后端",
            "ai": "人工智能",
            "cloud-native": "云计算",
            "database": "数据库",
            "devops": "运维",
            "mobile": "移动开发",
            "security": "安全",
        }
        tag = sf_tags.get(category_name, "后端")

        count = 0
        for page in range(1, 30):
            if count >= max_articles:
                break

            url = f"https://segmentfault.com/t/{tag}/blogs?page={page}"
            try:
                resp = self._session.get(
                    url,
                    headers={"User-Agent": random.choice(USER_AGENTS)},
                    timeout=15,
                )
                soup = BeautifulSoup(resp.text, "html.parser")

                links = soup.select("h2.title a[href]")
                if not links:
                    break

                for link in links:
                    if count >= max_articles:
                        break

                    href = link.get("href", "")
                    title = link.get_text(strip=True)
                    if not href or not title:
                        continue

                    full_url = f"https://segmentfault.com{href}" if href.startswith("/") else href

                    self._rate_limit()
                    saved = self._save_article(full_url, title, category_name)
                    if saved:
                        count += 1

            except Exception as e:
                print(f"  SF page {page} error: {e}")
                break

        print(f"  SegmentFault '{category_name}': {count} articles")
        return count

    def _save_article(self, url: str, title: str, category: str) -> bool:
        try:
            resp = self._session.get(
                url,
                headers={"User-Agent": random.choice(USER_AGENTS)},
                timeout=15,
            )
            resp.encoding = "utf-8"
            soup = BeautifulSoup(resp.text, "html.parser")

            article = soup.select_one("article") or soup.select_one(".article-content")
            if not article:
                return False

            text = article.get_text(separator="\n")
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            clean_text = "\n".join(lines)

            if len(clean_text) < 50:
                return False

            doc_id = f"sf_{hash(url) % 10**10}"
            safe_title = re.sub(r'[^\w一-鿟\s-]', '', title)[:60].strip().replace(' ', '_')
            filename = f"segmentfault_{category}_{safe_title}_{doc_id[-8:]}.md"

            with open(self._raw_dir / filename, "w", encoding="utf-8") as f:
                f.write(f"# {title}\n\n{clean_text}")

            self._metadata.append({
                "doc_id": doc_id,
                "source": "segmentfault",
                "category": category,
                "title": title,
                "filename": filename,
                "url": url,
                "word_count": len(clean_text),
            })
            return True

        except Exception:
            return False


def crawl_all_alternates(
    output_dir: str,
    target_total: int = 1500,
    juejin_count: int = 0,
    delay_min: float = 1.0,
    delay_max: float = 3.0,
) -> int:
    """
    Crawl all alternate sources to reach target_total.

    Args:
        output_dir: Base output directory.
        target_total: Total article target (across all sources).
        juejin_count: Articles already collected from Juejin.
        delay_min, delay_max: Rate limiting.

    Returns:
        Total articles saved across alternate sources.
    """
    needed = target_total - juejin_count
    if needed <= 0:
        print(f"Already have {juejin_count} articles, no alternates needed.")
        return 0

    print(f"\nNeed ~{needed} more articles from alternate sources.")

    total = 0
    categories = ["frontend", "backend", "ai", "cloud-native", "database", "devops", "mobile"]

    # CSDN
    csdn = CSDNSpider(output_dir, delay_min, delay_max)
    for cat in categories:
        if total >= needed:
            break
        per_cat = min(200, needed - total)
        if per_cat > 0:
            total += csdn.crawl_category(cat, per_cat)

    # SegmentFault
    if total < needed:
        sf = SegmentFaultSpider(output_dir, delay_min, delay_max)
        for cat in categories:
            if total >= needed:
                break
            per_cat = min(200, needed - total)
            if per_cat > 0:
                total += sf.crawl_category(cat, per_cat)

    # Save combined metadata
    all_meta = csdn._metadata + sf._metadata
    meta_path = Path(output_dir) / "metadata_alternate.jsonl"
    with open(meta_path, "w", encoding="utf-8") as f:
        for m in all_meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"\n=== Alternate sources complete: {total} articles ===")
    return total


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./data")
    parser.add_argument("--target", type=int, default=1500)
    parser.add_argument("--juejin-count", type=int, default=0)
    args = parser.parse_args()

    crawl_all_alternates(args.output, args.target, args.juejin_count)
