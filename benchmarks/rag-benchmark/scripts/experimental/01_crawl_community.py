#!/usr/bin/env python3
"""
Step 1: Crawl technical articles from Juejin (and alternates if needed).

Usage:
    python scripts/01_crawl.py [--output data] [--target 1500]

Output:
    data/raw/           — Individual .md article files
    data/metadata.jsonl — Article metadata
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config
from data.crawler.juejin_spider import JuejinSpider
from data.crawler.alternate_sources import crawl_all_alternates


def main():
    config = load_config()
    crawler_cfg = config.crawler_config
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

    print("=" * 60)
    print("Step 1: Crawl Technical Articles")
    print("=" * 60)

    # Step 1a: Juejin
    juejin_enabled = crawler_cfg.get("juejin", {}).get("enabled", True)
    juejin_count = 0

    if juejin_enabled:
        max_per_cat = crawler_cfg.get("juejin", {}).get("max_per_category", 300)
        categories = crawler_cfg.get("juejin", {}).get("categories", [])

        spider = JuejinSpider(
            output_dir=output_dir,
            max_per_category=max_per_cat,
            delay_min=crawler_cfg.get("delay_min", 1.0),
            delay_max=crawler_cfg.get("delay_max", 3.0),
        )
        juejin_count = spider.crawl(categories=categories)
    else:
        print("Juejin crawling disabled in config.")

    # Step 1b: Alternate sources
    target = crawler_cfg.get("max_articles", 1500)
    min_target = crawler_cfg.get("min_articles", 1250)

    if juejin_count < min_target:
        alt_count = crawl_all_alternates(
            output_dir=output_dir,
            target_total=target,
            juejin_count=juejin_count,
            delay_min=crawler_cfg.get("delay_min", 1.0),
            delay_max=crawler_cfg.get("delay_max", 3.0),
        )
        total = juejin_count + alt_count
    else:
        total = juejin_count

    print(f"\nTotal articles: {total}")
    if total >= min_target:
        print(f"✅ Target met (≥{min_target} articles). Ready for Step 2.")
    else:
        print(f"⚠️  Only {total}/{min_target} articles. Consider running more sources.")


if __name__ == "__main__":
    main()
