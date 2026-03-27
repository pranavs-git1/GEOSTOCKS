"""
GEOSTOCKS — News Sentiment Pipeline
====================================
Downloads geopolitical news from The Guardian API, computes VADER sentiment,
extracts entities, scores importance, and saves news.parquet.

Strategy: date-range queries (NOT per-day) — fetches 15 months in ~40-60 total calls,
well within the Guardian free tier limit of 500 calls/day.

Functions
---------
- load_api_key()                        — Load GUARDIAN_API_KEY from .env
- fetch_guardian_articles()             — Paginated fetch for one keyword query
- fetch_all_guardian_articles()         — Loop over all GEOPOLITICAL_QUERIES
- compute_sentiment()                   — VADER compound + pos/neg/neu scores
- extract_entities()                    — Country + company keyword matching
- compute_importance_score()            — Heuristic 0-1 importance rating
- build_news_table()                    — Orchestrator; saves news.parquet
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config.settings import (
    END_DATE,
    GEOPOLITICAL_QUERIES,
    NEWS_PARQUET,
    START_DATE,
)

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

GUARDIAN_BASE_URL = "https://content.guardianapis.com/search"
PAGE_SIZE = 200          # Guardian max per page
RATE_LIMIT_SLEEP = 5.1  # seconds between API calls (Guardian: 12 calls/min max)
MAX_PAGES = 10           # safety cap — 10 pages × 200 = 2,000 articles per query

# Country keyword list for entity extraction (W-002: expanded + whole-word matched)
COUNTRY_KEYWORDS: list[str] = [
    "United States", "USA", "America", "American",
    "China", "Chinese", "Beijing",
    "Russia", "Russian", "Moscow",
    "Iran", "Iranian", "Tehran",
    "Israel", "Israeli",
    "Ukraine", "Ukrainian",
    "Saudi Arabia", "Saudi",
    "India", "Indian",
    "Turkey", "Turkish",
    "North Korea",
    "South Korea", "Korean",
    "Germany", "German",
    "France", "French",
    "United Kingdom", "UK", "Britain", "British",
    "Japan", "Japanese",
    "Taiwan", "Taiwanese",
    "Pakistan", "Pakistani",
    "Iraq", "Iraqi",
    "Syria", "Syrian",
    "Venezuela", "Venezuelan",
    "Cuba", "Cuban",
    "Brazil", "Brazilian",
    "Australia", "Australian",
    "Canada", "Canadian",
    "Mexico", "Mexican",
    "Poland", "Polish",
    "Netherlands", "Dutch",
    "Italy", "Italian",
    "Spain", "Spanish",
    "Sweden", "Swedish",
    "Finland", "Finnish",
    "Hungary", "Hungarian",
    "Romania", "Romanian",
    "NATO", "EU", "European Union", "OPEC",
    "United Nations", "IMF", "World Bank",
    "Gaza", "Palestine", "Palestinian", "Lebanon", "Lebanese",
    "Ethiopia", "Sudan", "Nigeria", "South Africa",
    "Argentina", "Colombia", "Chile",
    "Indonesia", "Vietnam", "Philippines", "Malaysia", "Singapore",
    "Thailand", "Bangladesh",
    "Afghanistan", "Myanmar",
    "Egypt", "Egypt", "Türkiye",
]

# Sector keyword → sector name mapping (W-002: tightened to reduce false positives)
SECTOR_KEYWORDS: dict[str, list[str]] = {
    "energy": [
        "crude oil", "natural gas", "oil price", "energy sector", "petroleum",
        "OPEC", "oil pipeline", "LNG", "oil refinery", "gasoline",
        "ExxonMobil", "Chevron", "ConocoPhillips", "BP", "Shell",
        "XOM", "CVX", "COP", "oil embargo", "oil sanctions", "oil supply",
        "renewable energy", "solar energy", "wind energy", "nuclear energy",
    ],
    "defense": [
        "military spending", "defense budget", "weapons system", "missile strike",
        "military conflict", "armed forces", "NATO alliance", "Pentagon",
        "Lockheed Martin", "Raytheon Technologies", "Northrop Grumman",
        "General Dynamics", "defense contractor", "arms deal", "weapons export",
        "LMT", "RTX", "NOC", "GD", "military aid", "fighter jet",
        "drone strike", "air defense", "missile defense",
    ],
    "airlines": [
        "airline industry", "aviation sector", "airport security",
        "commercial flight", "air travel", "airline ticket",
        "Delta Air Lines", "United Airlines", "Southwest Airlines",
        "American Airlines", "DAL", "UAL", "LUV", "AAL",
        "jet fuel cost", "flight cancellation", "airspace closure",
        "airline bankruptcy", "aviation fuel",
    ],
    "semiconductors": [
        "semiconductor", "microchip", "chip shortage", "chip supply",
        "NVIDIA", "AMD", "Intel", "TSMC", "Qualcomm", "Samsung chips",
        "NVDA", "INTC", "TSM", "semiconductor export", "chip ban",
        "chip manufacturing", "silicon wafer", "semiconductor fab",
        "chip technology", "AI chip", "GPU shortage",
    ],
    "banking": [
        "central bank", "banking sector", "interest rate decision",
        "Federal Reserve", "Fed rate", "bank failure", "banking crisis",
        "JPMorgan Chase", "Goldman Sachs", "Morgan Stanley", "Bank of America",
        "JPM", "BAC", "GS", "MS", "credit default", "bank regulation",
        "monetary policy", "quantitative easing", "financial crisis",
        "bank stress test", "Basel", "FDIC",
    ],
}

# High-importance trigger words for importance scoring (W-003: expanded)
IMPORTANCE_KEYWORDS: list[str] = [
    "sanctions", "invasion", "nuclear", "war", "conflict", "missile",
    "attack", "crisis", "collapse", "default", "recession", "ban",
    "tariffs", "trade war", "embargo", "ceasefire", "breakthrough",
    # Additional financial/geopolitical triggers
    "bankruptcy", "coup", "assassination", "explosion", "blockade",
    "airstrike", "occupation", "annexation", "referendum", "election fraud",
    "financial collapse", "currency crisis", "hyperinflation", "debt crisis",
    "market crash", "supply shock", "food crisis", "energy crisis",
]

_analyzer = SentimentIntensityAnalyzer()


# ─────────────────────────────────────────────────────────────
# 1. API Key
# ─────────────────────────────────────────────────────────────

def load_api_key() -> str:
    """Load GUARDIAN_API_KEY from .env. Raises ValueError if missing."""
    load_dotenv()
    key = os.getenv("GUARDIAN_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "GUARDIAN_API_KEY not set. Add it to .env:\n"
            "  GUARDIAN_API_KEY=your_key_here\n"
            "Get a free key at https://open-platform.theguardian.com/access/"
        )
    return key


# ─────────────────────────────────────────────────────────────
# 2. Guardian Fetch
# ─────────────────────────────────────────────────────────────

def fetch_guardian_articles(
    query: str,
    from_date: date,
    to_date: date,
    api_key: str,
    *,
    max_pages: int = MAX_PAGES,
) -> list[dict[str, Any]]:
    """
    Fetch all Guardian articles matching `query` across the full date range.
    Paginates until all results are fetched or max_pages is reached.

    Parameters
    ----------
    query : str
        Geopolitical keyword (e.g. "sanctions", "trade war").
    from_date : date
        Start of date range (inclusive).
    to_date : date
        End of date range (inclusive).
    api_key : str
        Guardian API key.
    max_pages : int
        Safety cap on pagination (default 10 → max 2,000 articles per query).

    Returns
    -------
    list[dict]
        List of raw article dicts from the Guardian API.
    """
    articles: list[dict[str, Any]] = []
    page = 1

    while page <= max_pages:
        params: dict[str, Any] = {
            "api-key": api_key,
            "q": query,
            "from-date": from_date.isoformat(),
            "to-date": to_date.isoformat(),
            "page-size": PAGE_SIZE,
            "page": page,
            # W-001 FIX: fetch bodyText so sentiment is computed on full article body
            "show-fields": "headline,trailText,bodyText",
            "order-by": "oldest",
        }

        try:
            resp = requests.get(GUARDIAN_BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
        except Exception as exc:
            print(f"  [WARN] Guardian request failed (query={query!r}, page={page}): {exc}")
            break

        body = resp.json().get("response", {})
        if body.get("status") != "ok":
            print(f"  [WARN] Guardian non-ok status for query={query!r}: {body.get('message','')}")
            break

        results = body.get("results", [])
        articles.extend(results)

        total_pages = body.get("pages", 1)
        print(
            f"  [Guardian] query={query!r:35s}  page={page}/{total_pages}"
            f"  fetched={len(results)}  cumulative={len(articles)}"
        )

        if page >= total_pages:
            break

        page += 1
        time.sleep(RATE_LIMIT_SLEEP)

    return articles


def fetch_all_guardian_articles(
    from_date: date,
    to_date: date,
    api_key: str,
    queries: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch Guardian articles for every query in GEOPOLITICAL_QUERIES.
    Deduplicates by URL before returning.

    Returns
    -------
    list[dict]
        All unique raw article dicts across all queries.
    """
    if queries is None:
        queries = GEOPOLITICAL_QUERIES

    all_articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] Fetching: {query!r}")
        results = fetch_guardian_articles(query, from_date, to_date, api_key)

        new_count = 0
        for article in results:
            url = article.get("webUrl", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                article["_query"] = query   # tag which query found this article
                all_articles.append(article)
                new_count += 1

        print(f"  → {new_count} new unique articles (total so far: {len(all_articles)})")

        if i < len(queries):
            time.sleep(RATE_LIMIT_SLEEP)

    print(f"\n✓ Guardian: {len(all_articles)} unique articles across {len(queries)} queries")
    return all_articles


# ─────────────────────────────────────────────────────────────
# 3. Sentiment
# ─────────────────────────────────────────────────────────────

def compute_sentiment(text: str, headline: str = "") -> dict[str, float]:
    """
    Compute VADER sentiment scores.

    W-001 FIX: `text` should be the article body (first 500 chars) when available.
    `headline` is scored separately as `headline_sentiment` — a distinct signal.

    Returns
    -------
    dict with keys: sentiment_score (compound on body), headline_sentiment,
                    sentiment_positive, sentiment_negative, sentiment_neutral
    """
    def _score(t: str) -> dict:
        if not t or not t.strip():
            return {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}
        return _analyzer.polarity_scores(t)

    body_scores = _score(text)
    head_scores = _score(headline) if headline else body_scores

    return {
        "sentiment_score":    round(body_scores["compound"], 4),
        "headline_sentiment": round(head_scores["compound"], 4),
        "sentiment_positive": round(body_scores["pos"], 4),
        "sentiment_negative": round(body_scores["neg"], 4),
        "sentiment_neutral":  round(body_scores["neu"], 4),
    }


# ─────────────────────────────────────────────────────────────
# 4. Entity Extraction
# ─────────────────────────────────────────────────────────────

def extract_entities(text: str) -> dict[str, list[str]]:
    """
    Extract country mentions and sector relevance from `text`.

    W-002 FIX: Uses whole-word regex matching (`\b...\b`) instead of
    substring `in` matching. This prevents false positives like
    "China" in "Indiana", "bank" in "bankruptcy", "oil" in "soil".

    Returns
    -------
    dict with keys: countries (list[str]), sectors (list[str]),
                    geopolitical_keywords (list[str])
    """
    if not text:
        return {"countries": [], "sectors": [], "geopolitical_keywords": []}

    countries = [
        c for c in COUNTRY_KEYWORDS
        if re.search(r'\b' + re.escape(c) + r'\b', text, re.IGNORECASE)
    ]

    sectors: list[str] = []
    for sector, keywords in SECTOR_KEYWORDS.items():
        if any(re.search(r'\b' + re.escape(kw) + r'\b', text, re.IGNORECASE) for kw in keywords):
            sectors.append(sector)

    geo_kw = [
        kw for kw in GEOPOLITICAL_QUERIES
        if re.search(r'\b' + re.escape(kw) + r'\b', text, re.IGNORECASE)
    ]

    return {
        "countries": sorted(set(countries)),
        "sectors": sorted(set(sectors)),
        "geopolitical_keywords": sorted(set(geo_kw)),
    }


# ─────────────────────────────────────────────────────────────
# 5. Importance Score
# ─────────────────────────────────────────────────────────────

def compute_importance_score(
    headline: str,
    summary: str,
    sentiment_score: float,
    section: str,
    sectors: list[str],
    geopolitical_keywords: list[str],
    body_char_count: int = 0,
) -> float:
    """
    Heuristic importance score in [0, 1].

    W-003 FIX: Removed |sentiment| component (conflated tone with importance).
    Added body length proxy. Expanded section set. More trigger words.

    Components
    ----------
    - High-importance trigger words in headline/summary  (0–0.40)
    - Section prominence (tiered: top/mid/low)           (0–0.25)
    - Sector relevance (number of sectors matched)       (0–0.15)
    - Geopolitical keyword count                         (0–0.10)
    - Body length proxy (longer articles = more detail)  (0–0.10)
    """
    score = 0.0
    combined = f"{headline} {summary}".lower()

    # Trigger words (up to 0.40)
    trigger_hits = sum(1 for kw in IMPORTANCE_KEYWORDS if kw.lower() in combined)
    score += min(trigger_hits / 5.0, 1.0) * 0.40

    # Section prominence (up to 0.25) — W-003: tiered instead of binary
    top_sections = {"world", "us-news", "politics", "global"}
    mid_sections = {"business", "technology", "science", "environment",
                    "global-development", "money"}
    section_lower = section.lower()
    if section_lower in top_sections:
        score += 0.25
    elif section_lower in mid_sections:
        score += 0.12

    # Sector relevance (up to 0.15) — W-003: reward more sectors
    score += min(len(sectors) / 3.0, 1.0) * 0.15

    # Geopolitical keyword count (up to 0.10)
    score += min(len(geopolitical_keywords) / 3.0, 1.0) * 0.10

    # Body length proxy (up to 0.10) — longer articles indicate depth
    if body_char_count > 2000:
        score += 0.10
    elif body_char_count > 800:
        score += 0.05

    return round(min(score, 1.0), 4)


# ─────────────────────────────────────────────────────────────
# 6. Parse Raw Guardian Articles → Structured Rows
# ─────────────────────────────────────────────────────────────

def _parse_guardian_article(article: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a raw Guardian API result dict into a structured news row."""
    url = article.get("webUrl", "")
    if not url:
        return None

    # Stable article ID
    article_id = hashlib.md5(url.encode()).hexdigest()[:16]

    # Date — strip timezone so all dates are tz-naive
    pub_str = article.get("webPublicationDate", "")
    try:
        publish_date = pd.to_datetime(pub_str, utc=True).tz_localize(None).normalize()
    except Exception:
        return None

    # Text — W-001 FIX: use bodyText for sentiment when available
    fields = article.get("fields", {}) or {}
    headline = fields.get("headline") or article.get("webTitle", "")
    summary = fields.get("trailText", "") or ""
    section = article.get("sectionId", "")

    # Body text: first 500 chars for sentiment (representative, not too slow)
    body_raw = fields.get("bodyText", "") or ""
    # Strip HTML tags if any leaked through
    body_clean = re.sub(r'<[^>]+>', ' ', body_raw).strip()
    body_clean = re.sub(r'\s+', ' ', body_clean)
    sentiment_text = body_clean[:500] if body_clean else f"{headline}. {summary}"
    body_char_count = len(body_clean)

    # NLP — W-001: sentiment on body, headline scored separately
    sentiment = compute_sentiment(sentiment_text, headline=headline)
    # Entity extraction on combined headline + summary + first 300 chars of body
    entity_text = f"{headline}. {summary}. {body_clean[:300]}"
    entities = extract_entities(entity_text)
    importance = compute_importance_score(
        headline=headline,
        summary=summary,
        sentiment_score=sentiment["sentiment_score"],
        section=section,
        sectors=entities["sectors"],
        geopolitical_keywords=entities["geopolitical_keywords"],
        body_char_count=body_char_count,
    )

    return {
        "article_id": article_id,
        "publish_date": publish_date,
        "source": "guardian",
        "headline": headline,
        "summary": summary,
        "url": url,
        "section": section,
        "query_matched": article.get("_query", ""),
        **sentiment,
        "importance_score": importance,
        "countries": entities["countries"],
        "sectors": entities["sectors"],
        "geopolitical_keywords": entities["geopolitical_keywords"],
    }


# ─────────────────────────────────────────────────────────────
# 7. Build news.parquet — Orchestrator
# ─────────────────────────────────────────────────────────────

def build_news_table(
    from_date: date | None = None,
    to_date: date | None = None,
    output_path: Path | None = None,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """
    Full pipeline: fetch → parse → sentiment → entities → importance → save.

    Parameters
    ----------
    from_date : date, optional
        Start date (default: settings.START_DATE).
    to_date : date, optional
        End date (default: settings.END_DATE).
    output_path : Path, optional
        Where to save news.parquet (default: settings.NEWS_PARQUET).
    force : bool
        If False and output_path already exists, skip download and return
        the cached file. If True, always re-download.

    Returns
    -------
    pd.DataFrame
        The complete news DataFrame.
    """
    from_date = from_date or START_DATE
    to_date = to_date or END_DATE
    output_path = Path(output_path or NEWS_PARQUET)

    if not force and output_path.exists():
        print(f"[news_pipeline] {output_path.name} already exists — loading cached file.")
        print("  Pass force=True to re-download.")
        return pd.read_parquet(output_path)

    print("=" * 60)
    print("GEOSTOCKS — News Pipeline")
    print(f"Date range : {from_date} → {to_date}")
    print(f"Queries    : {len(GEOPOLITICAL_QUERIES)}")
    print(f"Output     : {output_path}")
    print("=" * 60)

    # Load key
    api_key = load_api_key()

    # Fetch
    raw_articles = fetch_all_guardian_articles(from_date, to_date, api_key)

    if not raw_articles:
        raise RuntimeError(
            "No articles fetched. Check network connection and API key."
        )

    # Parse
    print(f"\n[news_pipeline] Parsing {len(raw_articles)} raw articles...")
    rows: list[dict[str, Any]] = []
    for article in raw_articles:
        row = _parse_guardian_article(article)
        if row is not None:
            rows.append(row)

    print(f"[news_pipeline] Parsed: {len(rows)}/{len(raw_articles)} articles retained")

    # Build DataFrame
    df = pd.DataFrame(rows)
    df["publish_date"] = pd.to_datetime(df["publish_date"], utc=True).dt.tz_localize(None)
    df = df.sort_values("publish_date").reset_index(drop=True)

    # Filter to requested date range
    start_ts = pd.Timestamp(from_date)
    end_ts = pd.Timestamp(to_date)
    df = df[(df["publish_date"] >= start_ts) & (df["publish_date"] <= end_ts)].copy()

    # Dedup by article_id (same article fetched by multiple queries)
    df = df.drop_duplicates(subset="article_id").reset_index(drop=True)

    print(f"[news_pipeline] After date filter + dedup: {len(df)} articles")
    print(f"[news_pipeline] Date range: {df['publish_date'].min().date()} → {df['publish_date'].max().date()}")
    print(f"[news_pipeline] Unique days: {df['publish_date'].dt.date.nunique()}")
    print(f"[news_pipeline] Sentiment mean: {df['sentiment_score'].mean():.3f}")
    print(f"[news_pipeline] Importance mean: {df['importance_score'].mean():.3f}")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\n✓ Saved: {output_path}  ({len(df):,} rows, {size_mb:.2f} MB)")

    return df


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = build_news_table(force=True)
    print(f"\nFinal shape: {df.shape}")
    print(df.dtypes)
    print(df.head(3).to_string())
