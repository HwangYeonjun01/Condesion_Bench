#!/bin/bash
set -euo pipefail

: "${OPENAI_API_KEY:?Set OPENAI_API_KEY to summarize market news}"
: "${MASSIVE_API_KEY:?Set MASSIVE_API_KEY to collect ticker news}"

mkdir -p data

# Step 1: Collect stock market news links
python src/zacklink.py \
    --start "${1:-2024-10-01}" \
    --end "${2:-2025-09-30}" \
    --pages "${3:-1}" "${4:-11}" \
    --group 59 \
    --out data/stock_market_news.csv

# Step 2: Crawl article bodies
python src/zackbody.py \
    --input data/stock_market_news.csv \
    --output data/crawled_articles_realtime.csv

# Step 3: Generate summaries using GPT-4o
python src/tldr.py \
    --input data/crawled_articles_realtime.csv \
    --output data/tldr_with_gpt.csv

# Step 4: Generate samples
python src/sample_generation.py

# Step 5: Generate conditions
python src/condition_generation.py
