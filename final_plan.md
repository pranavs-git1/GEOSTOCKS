# GEOSTOCKS — Final Execution Plan

## Master Blueprint for the Geopolitical Market Intelligence System

**Created:** 13 March 2026
**Status:** Phase 1 — Dataset Construction
**Author:** Planning Agent
**Audience:** Worker models, developer (Vedansh), and future AI assistants

---

# Table of Contents

1. [Project Summary](#1-project-summary)
2. [Repository Structure](#2-repository-structure)
3. [Environment & Tooling Setup](#3-environment--tooling-setup)
4. [Milestone Map](#4-milestone-map)
5. [Milestone 1 — GDELT Event Ingestion Pipeline](#5-milestone-1--gdelt-event-ingestion-pipeline)
6. [Milestone 2 — News Sentiment Pipeline](#6-milestone-2--news-sentiment-pipeline)
7. [Milestone 3 — Financial Market Data Pipeline](#7-milestone-3--financial-market-data-pipeline)
8. [Milestone 4 — Macroeconomic Indicators Pipeline](#8-milestone-4--macroeconomic-indicators-pipeline)
9. [Milestone 5 — Feature Engineering & Daily Aggregation](#9-milestone-5--feature-engineering--daily-aggregation)
10. [Milestone 6 — Training Dataset Assembly](#10-milestone-6--training-dataset-assembly)
11. [Milestone 7 — Exploratory Data Analysis (EDA)](#11-milestone-7--exploratory-data-analysis-eda)
12. [Milestone 8 — ML Model Development](#12-milestone-8--ml-model-development)
13. [Milestone 9 — Stock Ranking System](#13-milestone-9--stock-ranking-system)
14. [Milestone 10 — Dashboard & Visualization](#14-milestone-10--dashboard--visualization)
15. [API Keys & Secrets Management](#15-api-keys--secrets-management)
16. [Sector & Stock Universe](#16-sector--stock-universe)
17. [GDELT Column Reference](#17-gdelt-column-reference)
18. [Risk Register & Fallbacks](#18-risk-register--fallbacks)
19. [Testing Strategy](#19-testing-strategy)
20. [Coding Standards for Worker Models](#20-coding-standards-for-worker-models)

---

# 1. Project Summary

Build an AI system that:
1. Ingests geopolitical events (GDELT), news sentiment, financial market data, and macroeconomic indicators.
2. Engineers features and aggregates them into daily geopolitical signals.
3. Trains ML models to predict **sector-level** market movements (direction + magnitude).
4. Ranks individual stocks within predicted sectors.
5. Integrates GenAI (via OpenRouter) for LLM-powered geopolitical briefings and prediction explanations.
6. Presents results through a **Next.js + Tailwind** dashboard deployed free on Vercel.

**Core philosophy:** Data quality over model complexity. Phase 1 (Milestones 1–6) is entirely about building a bulletproof dataset. Models come later.

---

# 2. Repository Structure

The final project should have this structure. Build it incrementally as each milestone is completed.

```
GEOSTOCKS/
├── .env                          # API keys (NEVER commit)
├── .env.example                  # Template for API keys
├── .gitignore
├── requirements.txt              # Pinned dependencies
├── document.md                   # Architecture doc (existing)
├── final_plan.md                 # This file
├── README.md                     # Project readme
│
├── config/
│   ├── __init__.py
│   ├── settings.py               # Central config (paths, API URLs, date ranges, sectors, tickers)
│   └── constants.py              # GDELT column names, CAMEO code mappings, sector mappings
│
├── data/
│   ├── raw/
│   │   ├── gdelt/                # Raw GDELT CSV files (one per 15-min window or daily)
│   │   ├── news/                 # Raw news JSON responses
│   │   ├── market/               # Raw market price CSVs
│   │   └── macro/                # Raw FRED data CSVs
│   ├── processed/
│   │   ├── events.parquet        # Cleaned GDELT events
│   │   ├── news.parquet          # Cleaned news articles
│   │   ├── market.parquet        # Cleaned market prices
│   │   ├── macro.parquet         # Cleaned macro indicators
│   │   └── aggregated.parquet    # Daily aggregated event features
│   └── final/
│       └── training_dataset.parquet  # The final ML-ready dataset
│
├── pipelines/
│   ├── __init__.py
│   ├── gdelt_pipeline.py         # GDELT download, parse, clean, store
│   ├── news_pipeline.py          # Guardian + MarketAux fetch, parse, sentiment
│   ├── market_pipeline.py        # Polygon / yfinance fetch, clean, derive returns
│   ├── macro_pipeline.py         # FRED fetch, clean
│   ├── feature_engineering.py    # Aggregation, rolling windows, derived features
│   └── dataset_builder.py        # Merge all sources into final training dataset
│
├── models/
│   ├── __init__.py
│   ├── sector_model.py           # Sector direction/return prediction
│   ├── stock_ranker.py           # Stock ranking within sectors
│   └── evaluate.py               # Backtesting & evaluation metrics
│
├── utils/
│   ├── __init__.py
│   ├── llm_utils.py              # OpenRouter GenAI — briefings, SHAP narratives, risk assessment
│   ├── date_utils.py             # Date range generation, window calculations
│   ├── io_utils.py               # Parquet read/write, CSV helpers
│   └── logging_utils.py          # Structured logging
│
├── dashboard/                    # Next.js + Tailwind + Recharts (deployed on Vercel)
│   ├── package.json
│   ├── next.config.js
│   ├── tailwind.config.js
│   ├── public/
│   ├── app/
│   │   ├── layout.tsx
│   │   ├── page.tsx              # Home — sector heatmap, top 3 stocks, confidence
│   │   ├── briefing/page.tsx     # LLM geopolitical briefing
│   │   ├── backtest/page.tsx     # Historical P&L, Sharpe, drawdown
│   │   ├── explorer/page.tsx     # Feature explorer: sentiment, GDELT, macro
│   │   └── api/
│   │       ├── predict/route.ts  # Model prediction JSON
│   │       └── briefing/route.ts # OpenRouter → markdown briefing
│   ├── components/               # shadcn/ui + custom chart components
│   └── lib/                      # Data loading, formatting helpers
│
├── notebooks/
│   ├── 01_gdelt_exploration.ipynb
│   ├── 02_news_exploration.ipynb
│   ├── 03_market_exploration.ipynb
│   ├── 04_macro_exploration.ipynb
│   ├── 05_feature_engineering.ipynb
│   ├── 06_eda.ipynb
│   ├── 07_modeling.ipynb
│   └── 08_stock_ranking.ipynb
│
├── tests/
│   ├── test_gdelt_pipeline.py
│   ├── test_news_pipeline.py
│   ├── test_market_pipeline.py
│   ├── test_macro_pipeline.py
│   ├── test_feature_engineering.py
│   └── test_dataset_builder.py
│
└── utils/
    ├── __init__.py
    ├── date_utils.py             # Date range generation, window calculations
    ├── io_utils.py               # Parquet read/write, CSV helpers
    └── logging_utils.py          # Structured logging
```

---

# 3. Environment & Tooling Setup

## 3.1 Python Environment

```bash
python -m venv venv
source venv/bin/activate
```

## 3.2 Core Dependencies

Create a **clean** `requirements.txt` with only what the project needs:

```
# Data
pandas>=2.2
numpy>=2.0
pyarrow>=15.0
polars>=1.0           # Optional: faster for large GDELT files

# HTTP & APIs
requests>=2.31
aiohttp>=3.9          # Async downloads for GDELT bulk fetch
httpx>=0.27

# Financial Data
yfinance>=0.2.36
fredapi>=0.5.2        # FRED API wrapper

# NLP & Sentiment
textblob>=0.18        # Lightweight sentiment (for news headlines)
vaderSentiment>=3.3.2 # Finance-tuned sentiment

# ML
scikit-learn>=1.4
xgboost>=2.0
lightgbm>=4.3
shap>=0.45            # Model explainability

# Visualization
matplotlib>=3.8
seaborn>=0.13
plotly>=5.18

# Dashboard
streamlit>=1.30

# Utilities
python-dotenv>=1.0
tqdm>=4.66
loguru>=0.7

# Jupyter
ipykernel>=6.29
jupyter>=1.0
```

## 3.3 API Keys Required

| Service | Key Name | How to Get | Free Tier |
|---------|----------|------------|-----------|
| GDELT | None needed | Open data | ✅ Unlimited |
| Guardian API | `GUARDIAN_API_KEY` | https://open-platform.theguardian.com/access/ | ✅ 500 calls/day |
| MarketAux | `MARKETAUX_API_KEY` | https://www.marketaux.com/ | ⏸️ Deferred (post-MVP) |
| Polygon.io | `POLYGON_API_KEY` | https://polygon.io/ | ✅ 5 calls/min (using yfinance instead) |
| FRED | `FRED_API_KEY` | https://fred.stlouisfed.org/docs/api/api_key.html | ✅ 120 calls/min |
| OpenRouter | `OPENROUTER_API_KEY` | https://openrouter.ai/ | ✅ Pay-per-token (user has keys) |

**Priority note for worker models:** Start with free/no-key sources first (GDELT, yfinance, FRED). Add premium APIs later.

## 3.4 `.env` File Template

```
GUARDIAN_API_KEY=your_key_here
MARKETAUX_API_KEY=your_key_here          # Deferred — post-MVP
POLYGON_API_KEY=your_key_here
FRED_API_KEY=your_key_here
OPENROUTER_API_KEY=your_key_here         # GenAI briefings + explanations
```

---

# 4. Milestone Map

| # | Milestone | Notebook | Scripts | Session | Dependencies |
|---|-----------|----------|---------|---------|--------------|
| 1 | GDELT Event Ingestion | `01_gdelt_exploration.ipynb` | `gdelt_pipeline.py` | 1–3 | None |
| 2 | News Sentiment Pipeline | `02_news_exploration.ipynb` | `news_pipeline.py` | 3–4 | Guardian key |
| 3 | Financial Market Data | `03_market_exploration.ipynb` | `market_pipeline.py` | 3–4 | yfinance |
| 4 | Macroeconomic Indicators | `04_macro_exploration.ipynb` | `macro_pipeline.py` | 4 | FRED key |
| 5 | Feature Engineering | `05_feature_engineering.ipynb` | `feature_engineering.py` | 5–6 | Milestones 1–4 |
| 6 | Training Dataset Assembly | (in 05 notebook) | `dataset_builder.py` | 6 | Milestone 5 |
| 7 | Quality Fixes + Weakness Audit | `04 (updated)` | Multiple fixes | 7 | Milestone 6 |
| 8 | GDELT Rebuild + Final Dataset | `01 + 05 (re-run)` | `gdelt_pipeline.py`, `feature_engineering.py` | 8 | Milestone 7 |
| 9 | Baseline Models + Walk-Forward CV | `06_baseline_models.ipynb` | `sector_model.py`, `evaluate.py` | 9 | Milestone 8 |
| 10 | XGBoost/LightGBM + GenAI wiring | `07_advanced_models.ipynb` | `sector_model.py`, `llm_utils.py` (already built) | 10 | Milestone 9 |
| 11 | Stock Ranker + Backtesting | `08_evaluation.ipynb` | `stock_ranker.py`, `evaluate.py` | 11 | Milestone 10 |
| 12 | Dashboard Build (Next.js + Tailwind) | — | `dashboard/` | 12 | Milestones 10–11 |
| 13 | Live Engine + AI Explains + Superstar Polish | — | `live_pipeline.py`, `AiExplainButton`, `paper_trader.py`, `alert_engine.py` | 13 | Milestone 12 |
| 14 | Deploy (Vercel) + Final Docs | — | All | 14 | Session 13 |

**Each milestone follows the pattern:** Explore in notebook → Validate → Refactor into pipeline script → Test → Move on.

---

# 5. Milestone 1 — GDELT Event Ingestion Pipeline

## 5.1 What We Already Have

- A working notebook (`01.ipynb`) that downloads a single GDELT 15-minute export file
- One raw CSV (`events.csv`) with ~2381 rows from a single 15-min snapshot
- The GDELT V2 data uses **tab-separated** files with **no headers**

## 5.2 GDELT Data Architecture

GDELT V2 publishes updates every 15 minutes. Each update file is a `.zip` containing a tab-delimited CSV. To build a 10-year dataset, we need to download thousands of these files.

**Two approaches (choose one):**

### Approach A — Bulk Download from Raw Files (Recommended for learning)
- GDELT publishes a master file list at: `http://data.gdeltproject.org/gdeltv2/masterfilelist.txt`
- Each line contains a file size, hash, and URL
- Filter for `.export.CSV.zip` files (events only, not mentions or GKG)
- Download files within your target date range

### Approach B — Google BigQuery (Faster for large-scale)
- GDELT is available as `gdelt-bq.gdeltv2.events` in BigQuery
- Can query 10 years of data with SQL and export as CSV
- Requires Google Cloud account (free tier gives 1TB/month of queries)

**Recommendation for this project:** Start with Approach A for recent data (last 30–90 days) to build and test the pipeline. Use BigQuery for the full 10-year historical backfill later.

## 5.3 GDELT Column Mapping

The raw files have 61 columns with NO headers. Here is the exact column mapping to use:

```python
GDELT_COLUMNS = [
    'GLOBALEVENTID', 'SQLDATE', 'MonthYear', 'Year', 'FractionDate',
    'Actor1Code', 'Actor1Name', 'Actor1CountryCode', 'Actor1KnownGroupCode',
    'Actor1EthnicCode', 'Actor1Religion1Code', 'Actor1Religion2Code',
    'Actor1Type1Code', 'Actor1Type2Code', 'Actor1Type3Code',
    'Actor2Code', 'Actor2Name', 'Actor2CountryCode', 'Actor2KnownGroupCode',
    'Actor2EthnicCode', 'Actor2Religion1Code', 'Actor2Religion2Code',
    'Actor2Type1Code', 'Actor2Type2Code', 'Actor2Type3Code',
    'IsRootEvent', 'EventCode', 'EventBaseCode', 'EventRootCode',
    'QuadClass', 'GoldsteinScale', 'NumMentions', 'NumSources', 'NumArticles',
    'AvgTone',
    'Actor1Geo_Type', 'Actor1Geo_FullName', 'Actor1Geo_CountryCode',
    'Actor1Geo_ADM1Code', 'Actor1Geo_ADM2Code', 'Actor1Geo_Lat', 'Actor1Geo_Long',
    'Actor1Geo_FeatureID',
    'Actor2Geo_Type', 'Actor2Geo_FullName', 'Actor2Geo_CountryCode',
    'Actor2Geo_ADM1Code', 'Actor2Geo_ADM2Code', 'Actor2Geo_Lat', 'Actor2Geo_Long',
    'Actor2Geo_FeatureID',
    'ActionGeo_Type', 'ActionGeo_FullName', 'ActionGeo_CountryCode',
    'ActionGeo_ADM1Code', 'ActionGeo_ADM2Code', 'ActionGeo_Lat', 'ActionGeo_Long',
    'ActionGeo_FeatureID',
    'DATEADDED', 'SOURCEURL'
]
```

## 5.4 Key Fields We Care About

| Field | Type | Why It Matters |
|-------|------|---------------|
| `SQLDATE` | int (YYYYMMDD) | Event date — our primary time axis |
| `EventCode` | str (CAMEO code) | Classifies event type (military=19x, sanctions=16x, protests=14x, diplomacy=04x) |
| `EventRootCode` | str (2 digits) | Top-level event category |
| `QuadClass` | int (1–4) | 1=Verbal Cooperation, 2=Material Cooperation, 3=Verbal Conflict, 4=Material Conflict |
| `GoldsteinScale` | float (-10 to +10) | Theoretical impact score. Negative = conflict, Positive = cooperation |
| `NumMentions` | int | How many news mentions — proxy for event importance |
| `NumSources` | int | How many distinct sources covered it |
| `AvgTone` | float (-100 to +100) | Average tone of coverage. Negative = negative sentiment |
| `Actor1CountryCode` | str (3-letter) | Country of first actor |
| `Actor2CountryCode` | str (3-letter) | Country of second actor |
| `ActionGeo_CountryCode` | str (2-letter FIPS) | Where the event happened |
| `ActionGeo_Lat` | float | Latitude of event |
| `ActionGeo_Long` | float | Longitude of event |
| `IsRootEvent` | int (0/1) | Whether this is the "main" event in the article |

## 5.5 CAMEO Event Code Mapping

This is CRITICAL for classifying events into our categories:

```python
CAMEO_EVENT_CATEGORIES = {
    'military': ['18', '19', '20'],        # 18=Assault, 19=Fight, 20=Use conventional force
    'sanctions': ['16'],                    # 16=Reduce relations (includes sanctions)
    'protests': ['14'],                     # 14=Protest
    'diplomatic': ['04', '05', '06'],       # 04=Consult, 05=Diplomatic cooperation, 06=Material cooperation
    'economic_policy': ['07', '08', '09'],  # 07=Provide aid, 08=Yield, 09=Investigate
    'threats': ['13', '15', '17'],          # 13=Threaten, 15=Exhibit force, 17=Coerce
    'cooperation': ['01', '02', '03'],      # 01=Make public statement, 02=Appeal, 03=Express intent
}
```

## 5.6 Step-by-Step Implementation

### Step 1: Create `config/settings.py`

```python
from pathlib import Path
from datetime import date

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FINAL_DIR = DATA_DIR / "final"

# GDELT
GDELT_BASE_URL = "http://data.gdeltproject.org/gdeltv2/"
GDELT_MASTER_LIST = "http://data.gdeltproject.org/gdeltv2/masterfilelist.txt"
GDELT_RAW_DIR = RAW_DIR / "gdelt"

# Date range for historical data
START_DATE = date(2016, 1, 1)
END_DATE = date(2026, 3, 12)

# For initial development, use a shorter range:
DEV_START_DATE = date(2025, 1, 1)
DEV_END_DATE = date(2026, 3, 12)
```

### Step 2: Create `config/constants.py`

Put the `GDELT_COLUMNS` list and `CAMEO_EVENT_CATEGORIES` dict here.

### Step 3: Create `pipelines/gdelt_pipeline.py`

This script must:

1. **`get_file_list(start_date, end_date)`** — Fetch the master file list from GDELT, parse it, filter to `.export.CSV.zip` files within the date range. Return list of URLs.

2. **`download_file(url, output_dir)`** — Download a single zip file. Use `requests` with retry logic (GDELT sometimes returns 404 for very recent files). Save to `data/raw/gdelt/`. Skip if already downloaded.

3. **`download_all(urls, output_dir, max_concurrent=5)`** — Download all files. Use `tqdm` for progress. Implement rate limiting (be polite — max 5 requests/second). Consider using `aiohttp` for async downloads.

4. **`parse_single_file(zip_path)`** — Open zip, read the CSV inside with `pd.read_csv(path, sep='\t', header=None, names=GDELT_COLUMNS, dtype=str)`. Using `dtype=str` prevents issues with mixed types. Return DataFrame.

5. **`clean_events(df)`** — Cleaning steps:
   - Convert `SQLDATE` to proper `datetime` → create `event_date` column
   - Convert `GoldsteinScale`, `AvgTone`, `NumMentions`, `NumSources` to numeric (coerce errors)
   - Convert `ActionGeo_Lat`, `ActionGeo_Long` to float
   - Filter to `IsRootEvent == 1` (reduces duplicates significantly — about 60% fewer rows)
   - Drop rows where `EventCode` is null
   - Drop rows where `SQLDATE` is outside our date range (GDELT sometimes includes historical events in recent files)

6. **`classify_event(event_code)`** — Map CAMEO EventRootCode to our categories using `CAMEO_EVENT_CATEGORIES`. Return category string or 'other'.

7. **`assign_region(country_code)`** — Map FIPS country codes to regions:
   ```python
   REGION_MAP = {
       'US': 'north_america', 'CA': 'north_america', 'MX': 'north_america',
       'UK': 'europe', 'FR': 'europe', 'GM': 'europe', 'IT': 'europe', 'SP': 'europe',
       'PL': 'europe', 'UP': 'europe',  # UP = Ukraine in FIPS
       'IR': 'middle_east', 'IS': 'middle_east', 'SA': 'middle_east', 'IZ': 'middle_east',
       'SY': 'middle_east', 'TU': 'middle_east', 'LE': 'middle_east', 'YM': 'middle_east',
       'CH': 'asia', 'JA': 'asia', 'KS': 'asia', 'KN': 'asia', 'IN': 'asia',
       'TW': 'asia', 'TH': 'asia',
       'RS': 'russia',
       # ... extend as needed
   }
   ```
   Note: GDELT Geo fields use **FIPS** country codes, NOT ISO. 'GM' = Germany, 'UP' = Ukraine, etc.

8. **`build_events_table(raw_dir, output_path)`** — Orchestrator: parse all files, clean, classify, assign regions, concatenate, deduplicate on `GLOBALEVENTID`, save as Parquet.

### Step 4: Build and test in notebook `01_gdelt_exploration.ipynb`

The notebook should:
- Demonstrate downloading a single day's data
- Show the raw data structure with proper column names
- Show value distributions for key fields (EventCode, QuadClass, GoldsteinScale)
- Demonstrate the cleaning pipeline on a sample
- Verify event classification works
- Show the final cleaned event schema
- Save a sample processed file

### Step 5: Scale up

- Download 30 days of data as a test batch
- Run the full pipeline on it
- Check for data quality issues (missing values, duplicates, outliers)
- Then expand to 3 months, 1 year, full range

## 5.7 Expected Output Schema: `events.parquet`

| Column | Type | Description |
|--------|------|-------------|
| event_id | int64 | GLOBALEVENTID |
| event_date | datetime64 | Parsed from SQLDATE |
| event_type | str | Our category: military, sanctions, protests, diplomatic, economic_policy, threats, cooperation, other |
| event_code | str | Raw CAMEO EventCode |
| event_root_code | str | First 2 digits of EventCode |
| quad_class | int | 1–4 |
| goldstein_score | float | -10 to +10 |
| tone_score | float | AvgTone |
| mention_count | int | NumMentions |
| source_count | int | NumSources |
| actor1_country | str | Actor1CountryCode (CAMEO 3-letter) |
| actor2_country | str | Actor2CountryCode (CAMEO 3-letter) |
| action_country | str | ActionGeo_CountryCode (FIPS 2-letter) |
| region | str | Mapped region name |
| latitude | float | ActionGeo_Lat |
| longitude | float | ActionGeo_Long |
| conflict_intensity | float | Derived: abs(GoldsteinScale) for QuadClass 3 or 4, else 0 |
| cooperation_intensity | float | Derived: GoldsteinScale for QuadClass 1 or 2, else 0 |
| source_url | str | SOURCEURL |

## 5.8 Gotchas & Pitfalls

- **GDELT files are BIG.** A single day can have 100k+ events across all 15-min files. 10 years = hundreds of millions of rows. Filter early.
- **Duplicate events.** The same event appears in multiple 15-min files. Always deduplicate on `GLOBALEVENTID`.
- **Country code confusion.** Actor fields use CAMEO codes (3-letter, e.g., `USA`, `IRN`). Geo fields use FIPS codes (2-letter, e.g., `US`, `IR`). These are NOT the same as ISO codes.
- **Missing data.** Many events have no Actor2 or no Geo data. Handle gracefully.
- **File availability.** Very old files might 404. Recent files might not be posted yet. Always handle HTTP errors.

---

# 6. Milestone 2 — News Sentiment Pipeline

## 6.1 Data Sources

### Guardian API (Primary — Free, Reliable)

- **Endpoint:** `https://content.guardianapis.com/search`
- **Rate limit:** 500 calls/day on free tier (12 calls/min)
- **Coverage:** Excellent for geopolitical news, global scope
- **Key params:**
  - `q` — search query (e.g., "sanctions", "military conflict")
  - `from-date`, `to-date` — date range
  - `section` — filter by section (world, politics, business)
  - `show-fields` — request `headline,trailText,bodyText`
  - `page-size` — max 200 results per page

### MarketAux (Secondary — Financial Focus)

- **Endpoint:** `https://api.marketaux.com/v1/news/all`
- **Rate limit:** 100 calls/day on free tier
- **Coverage:** Financial news with entity tagging
- **Key params:**
  - `symbols` — filter by stock ticker
  - `filter_entities` — true (get entity data)
  - `language` — en

### Strategy: Geopolitical Keyword Search

```python
GEOPOLITICAL_QUERIES = [
    "sanctions", "military conflict", "trade war", "tariffs",
    "oil prices", "OPEC", "nuclear", "missile", "invasion",
    "ceasefire", "peace talks", "supply chain", "semiconductor shortage",
    "interest rate", "federal reserve", "inflation", "recession",
    "NATO", "defense spending", "cybersecurity attack",
    "Middle East conflict", "China Taiwan", "Russia Ukraine",
]
```

## 6.2 Step-by-Step Implementation

### Create `pipelines/news_pipeline.py`

1. **`fetch_guardian_articles(query, from_date, to_date, api_key)`**
   - Paginate through results (max 200 per page)
   - Extract: headline, trail text, publication date, section, URL
   - Respect rate limits with `time.sleep(5)` between calls
   - Return list of article dicts

2. **`fetch_marketaux_articles(tickers, from_date, to_date, api_key)`**
   - Similar pagination logic
   - Extract: title, description, published_at, entities, sentiment
   - Return list of article dicts

3. **`compute_sentiment(text)`**
   - Use VADER sentiment analyzer (better for financial text than TextBlob)
   - Return compound score (-1 to +1)
   - Also compute: positive, negative, neutral scores

4. **`extract_entities(text)`**
   - Simple keyword matching for countries and companies
   - Use predefined lists of country names and company names from our sector/stock universe
   - Return list of matched entities

5. **`compute_importance_score(article)`**
   - Heuristic based on:
     - Number of geopolitical keywords matched (from `GEOPOLITICAL_QUERIES`)
     - Absolute sentiment score (more extreme = more important)
     - Source prominence (Guardian World section > other sections)
   - Normalize to 0–1 scale

6. **`build_news_table(from_date, to_date, output_path)`**
   - Fetch from both APIs for each day
   - Compute sentiment and importance for each article
   - Save as Parquet

## 6.3 Expected Output Schema: `news.parquet`

| Column | Type | Description |
|--------|------|-------------|
| article_id | str | Generated hash of URL |
| publish_date | datetime64 | Publication date |
| source | str | 'guardian' or 'marketaux' |
| headline | str | Article title |
| summary | str | Trail text or description |
| url | str | Article URL |
| sentiment_score | float | VADER compound (-1 to +1) |
| sentiment_positive | float | VADER positive score |
| sentiment_negative | float | VADER negative score |
| importance_score | float | Computed importance (0 to 1) |
| countries | list[str] | Detected country mentions |
| companies | list[str] | Detected company mentions |
| sectors | list[str] | Inferred sector relevance |
| geopolitical_keywords | list[str] | Matched keywords |

## 6.4 Daily Aggregation Preview

For the training dataset, we'll aggregate news per day:
- `avg_sentiment` — Average sentiment of all geopolitical articles
- `neg_article_count` — Count of articles with sentiment < -0.3
- `pos_article_count` — Count of articles with sentiment > 0.3
- `max_importance` — Maximum importance score that day
- `geopolitical_article_count` — Total geopolitical articles

## 6.5 Fallback: No API Key Available

If API keys aren't ready yet, create a mock dataset generator:
```python
def generate_mock_news(start_date, end_date, articles_per_day=10):
    # Generate synthetic news data with realistic distributions
    # Use random sentiment scores with slight negative skew
    # This lets you continue building downstream pipelines
```

---

# 7. Milestone 3 — Financial Market Data Pipeline

## 7.1 Data Sources

### yfinance (Primary — Free, No Key Needed)

- **Library:** `yfinance`
- **Coverage:** Historical daily OHLCV for all US stocks and ETFs
- **Limitations:** Rate-limited (but generous for daily data), no real-time
- **Best for:** Historical backfill of stock and ETF prices

### Polygon.io (Secondary — More Reliable)

- **Free tier:** 5 API calls/min, end-of-day data
- **Better for:** Reliable production data

### Sector ETF Strategy

Instead of tracking individual stocks first, track **sector ETFs** as proxies:

```python
SECTOR_ETFS = {
    'energy': 'XLE',
    'defense': 'ITA',
    'airlines': 'JETS',
    'semiconductors': 'SOXX',
    'banking': 'KBE',
}
```

This is cleaner because:
- One ticker per sector = simpler data pipeline
- ETF returns = sector returns by definition
- No survivorship bias issues

## 7.2 Stock Universe

```python
SECTOR_STOCKS = {
    'energy': ['XOM', 'CVX', 'COP', 'SLB', 'EOG', 'MPC', 'VLO', 'PSX', 'OXY', 'HAL'],
    'defense': ['LMT', 'RTX', 'NOC', 'GD', 'BA', 'LHX', 'HII', 'TXT', 'LDOS', 'KTOS'],
    'airlines': ['DAL', 'UAL', 'LUV', 'AAL', 'ALK', 'JBLU', 'SAVE', 'HA', 'SKYW', 'MESA'],
    'semiconductors': ['NVDA', 'AMD', 'INTC', 'TSM', 'AVGO', 'QCOM', 'TXN', 'MU', 'AMAT', 'LRCX'],
    'banking': ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'USB', 'PNC', 'TFC', 'SCHW'],
}
```

**Total: 50 stocks + 5 sector ETFs = 55 tickers**

## 7.3 Step-by-Step Implementation

### Create `pipelines/market_pipeline.py`

1. **`fetch_prices_yfinance(tickers, start_date, end_date)`**
   - Use `yfinance.download(tickers, start=start_date, end=end_date, group_by='ticker')`
   - This downloads all tickers in parallel
   - Return dict of DataFrames keyed by ticker

2. **`fetch_prices_polygon(ticker, start_date, end_date, api_key)`**
   - Fallback for when yfinance fails
   - Use REST endpoint: `https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}`
   - Handle pagination for long date ranges

3. **`compute_returns(df)`**
   - For each ticker's price DataFrame:
     - `daily_return = close.pct_change()`
     - `return_3d = close.pct_change(3)`
     - `return_7d = close.pct_change(7)`
     - `volatility_20d = daily_return.rolling(20).std()`
     - `volume_ma_20d = volume.rolling(20).mean()`
     - `volume_ratio = volume / volume_ma_20d`

4. **`compute_sector_returns(stock_prices, sector_map)`**
   - For each sector, compute equal-weighted average returns of constituent stocks
   - Also compute sector-level volume and volatility

5. **`build_market_table(tickers, start_date, end_date, output_path)`**
   - Fetch all prices
   - Compute all derived metrics
   - Long-format table: one row per ticker per date
   - Save as Parquet

## 7.4 Expected Output Schema: `market.parquet`

| Column | Type | Description |
|--------|------|-------------|
| date | datetime64 | Trading date |
| ticker | str | Stock/ETF ticker |
| sector | str | Sector name |
| is_etf | bool | Whether this is the sector ETF |
| open | float | Open price |
| high | float | High price |
| low | float | Low price |
| close | float | Close price |
| volume | int64 | Trading volume |
| daily_return | float | 1-day return |
| return_3d | float | 3-day return |
| return_7d | float | 7-day return |
| volatility_20d | float | 20-day rolling volatility |
| volume_ratio | float | Volume relative to 20-day average |

## 7.5 Important Notes

- **Trading days only.** Financial markets are closed on weekends and holidays. When joining with GDELT data (which is 7 days/week), forward-fill market data to cover non-trading days.
- **Stock splits and dividends.** Use `yfinance`'s adjusted close prices to handle splits automatically.
- **Delisted stocks.** Some stocks may have been delisted in the past 10 years. Handle `NaN` values gracefully.
- **Market hours.** US markets trade 9:30 AM – 4:00 PM ET. GDELT events happen 24/7. Events after market close affect the NEXT trading day.

---

# 8. Milestone 4 — Macroeconomic Indicators Pipeline

## 8.1 FRED Series IDs

```python
FRED_SERIES = {
    'oil_price': 'DCOILWTICO',          # WTI Crude Oil (daily)
    'vix': 'VIXCLS',                     # VIX Volatility Index (daily)
    'fed_funds_rate': 'DFF',             # Federal Funds Rate (daily)
    'treasury_10y': 'DGS10',             # 10-Year Treasury Yield (daily)
    'treasury_2y': 'DGS2',              # 2-Year Treasury Yield (daily)
    'usd_index': 'DTWEXBGS',            # Trade-Weighted USD Index (daily)
    'gold_price': 'GOLDAMGBD228NLBM',   # Gold Price London Fix (daily)
    'cpi': 'CPIAUCSL',                   # CPI (monthly — interpolate to daily)
    'unemployment': 'UNRATE',            # Unemployment Rate (monthly)
    'sp500': 'SP500',                    # S&P 500 Index (daily)
}
```

## 8.2 Step-by-Step Implementation

### Create `pipelines/macro_pipeline.py`

1. **`fetch_fred_series(series_id, start_date, end_date, api_key)`**
   - Use `fredapi` library: `Fred(api_key).get_series(series_id, start_date, end_date)`
   - Handle missing data (FRED has gaps on holidays)
   - Return pandas Series

2. **`interpolate_monthly(series)`**
   - For monthly series (CPI, Unemployment), resample to daily using forward-fill
   - This is standard practice — monthly macro data is released once but "active" all month

3. **`compute_derived_macro(df)`**
   - `oil_change_pct` — daily % change in oil price
   - `vix_change` — daily change in VIX
   - `yield_spread` — 10Y minus 2Y treasury (recession indicator)
   - `oil_7d_change` — 7-day rolling change in oil
   - `vix_ma_20d` — 20-day moving average of VIX
   - `gold_change_pct` — daily % change in gold

4. **`build_macro_table(start_date, end_date, output_path)`**
   - Fetch all series
   - Merge into single DataFrame on date
   - Compute derived features
   - Forward-fill missing days (weekends/holidays)
   - Save as Parquet

## 8.3 Expected Output Schema: `macro.parquet`

| Column | Type | Description |
|--------|------|-------------|
| date | datetime64 | Date |
| oil_price | float | WTI Crude USD/barrel |
| oil_change_pct | float | Daily % change |
| oil_7d_change | float | 7-day rolling change |
| vix | float | VIX index value |
| vix_change | float | Daily change |
| vix_ma_20d | float | 20-day moving average |
| fed_funds_rate | float | Fed funds rate % |
| treasury_10y | float | 10Y yield % |
| treasury_2y | float | 2Y yield % |
| yield_spread | float | 10Y - 2Y spread |
| usd_index | float | USD trade-weighted index |
| gold_price | float | Gold USD/oz |
| gold_change_pct | float | Daily % change |
| cpi | float | CPI index (interpolated daily) |
| unemployment | float | Unemployment rate % (interpolated daily) |
| sp500 | float | S&P 500 level |

## 8.4 Why These Specific Indicators?

| Indicator | Financial Relevance |
|-----------|-------------------|
| Oil price | Direct impact on Energy sector; cost input for Airlines |
| VIX | Market fear gauge — spikes during geopolitical crises |
| Fed funds rate | Impacts Banking sector profitability directly |
| Yield spread | Negative spread = recession signal → affects all sectors |
| USD index | Strong dollar hurts exporters (semiconductors, energy) |
| Gold price | Safe haven — rises during geopolitical uncertainty |
| CPI/Inflation | Fed policy driver → interest rate expectations |
| S&P 500 | General market context |

---

# 9. Milestone 5 — Feature Engineering & Daily Aggregation

This is where we transform raw data into ML-ready features. This milestone is the **most important** for model quality.

## 9.1 Event Aggregation

### Create `pipelines/feature_engineering.py`

**Function: `aggregate_daily_events(events_df)`**

Group events by `event_date` and compute:

```python
daily_features = {
    # Event counts by category
    'military_events_count': count where event_type == 'military',
    'sanctions_events_count': count where event_type == 'sanctions',
    'protest_events_count': count where event_type == 'protests',
    'diplomatic_events_count': count where event_type == 'diplomatic',
    'economic_policy_events_count': count where event_type == 'economic_policy',
    'threat_events_count': count where event_type == 'threats',
    'total_events_count': total count,

    # Intensity scores
    'avg_goldstein': mean GoldsteinScale,
    'min_goldstein': min GoldsteinScale (most conflictual event),
    'max_goldstein': max GoldsteinScale (most cooperative event),
    'avg_tone': mean AvgTone,
    'min_tone': min AvgTone,

    # Conflict vs. Cooperation
    'conflict_event_ratio': (QuadClass 3+4 count) / total_events,
    'material_conflict_count': count where QuadClass == 4,
    'total_conflict_intensity': sum of conflict_intensity,
    'total_cooperation_intensity': sum of cooperation_intensity,

    # Mention-weighted importance
    'weighted_goldstein': sum(GoldsteinScale * NumMentions) / sum(NumMentions),
    'total_mentions': sum of NumMentions,
    'max_mentions_single_event': max NumMentions,

    # Regional conflict scores (sum of |GoldsteinScale| for conflict events per region)
    'europe_conflict': sum of conflict_intensity where region == 'europe',
    'middle_east_conflict': sum of conflict_intensity where region == 'middle_east',
    'asia_conflict': sum of conflict_intensity where region == 'asia',
    'us_conflict': sum of conflict_intensity where region == 'north_america',
    'russia_conflict': sum of conflict_intensity where region == 'russia',
}
```

**Function: `add_rolling_features(daily_df, windows=[3, 7, 14, 30])`**

For each window, compute rolling averages:

```python
for window in windows:
    f'{col}_{window}d_avg' = rolling mean
    f'{col}_{window}d_sum' = rolling sum
    f'{col}_{window}d_std' = rolling std (captures volatility in event flow)

# Also compute change features:
    f'{col}_{window}d_change' = current value - rolling mean (momentum/deviation)
```

Apply this to: `military_events_count`, `total_conflict_intensity`, `europe_conflict`, `middle_east_conflict`, `asia_conflict`, `avg_goldstein`, `avg_tone`

## 9.2 News Feature Aggregation

**Function: `aggregate_daily_news(news_df)`**

```python
daily_news = {
    'news_avg_sentiment': mean sentiment_score,
    'news_min_sentiment': min sentiment_score,
    'news_negative_count': count where sentiment < -0.3,
    'news_positive_count': count where sentiment > 0.3,
    'news_article_count': total articles,
    'news_max_importance': max importance_score,
    'news_avg_importance': mean importance_score,
}
```

Also compute rolling 3d, 7d averages of `news_avg_sentiment`.

## 9.3 Market Feature Preparation

**Function: `prepare_sector_features(market_df, sector_etfs)`**

For each sector (using ETF prices):
```python
sector_features = {
    'sector_return_1d': ETF daily return,
    'sector_return_3d': ETF 3-day return,
    'sector_return_7d': ETF 7-day return,
    'sector_volatility_20d': ETF 20-day volatility,
    'sector_volume_ratio': ETF volume ratio,
    'sector_momentum_20d': ETF 20-day return (momentum),
    'sector_rsi_14': 14-day RSI (overbought/oversold indicator),
}
```

**RSI Calculation:**
```python
def compute_rsi(returns, window=14):
    gain = returns.where(returns > 0, 0).rolling(window).mean()
    loss = (-returns.where(returns < 0, 0)).rolling(window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))
```

## 9.4 Output Schema: `aggregated.parquet`

One row per date with all aggregated event + news features (sector-independent features only).

---

# 10. Milestone 6 — Training Dataset Assembly

## 10.1 The Merge

### Create `pipelines/dataset_builder.py`

**Function: `build_training_dataset(events_agg, news_agg, market_df, macro_df)`**

The final dataset has one row per **(date, sector)** pair.

```python
# For each date × sector combination:
training_row = {
    # Identifiers
    'date': date,
    'sector': sector_name,

    # === EVENT FEATURES (same across all sectors for a given date) ===
    'military_events_count': ...,
    'sanctions_events_count': ...,
    'protest_events_count': ...,
    'diplomatic_events_count': ...,
    'total_conflict_intensity': ...,
    'europe_conflict': ...,
    'middle_east_conflict': ...,
    'asia_conflict': ...,
    'us_conflict': ...,
    'russia_conflict': ...,
    'avg_goldstein': ...,
    'weighted_goldstein': ...,
    'conflict_event_ratio': ...,
    # ... + all rolling window features

    # === NEWS FEATURES (same across all sectors for a given date) ===
    'news_avg_sentiment': ...,
    'news_negative_count': ...,
    'news_article_count': ...,
    # ... + rolling features

    # === MACRO FEATURES (same across all sectors for a given date) ===
    'oil_price': ...,
    'oil_change_pct': ...,
    'vix': ...,
    'vix_change': ...,
    'fed_funds_rate': ...,
    'yield_spread': ...,
    'usd_index': ...,
    'gold_price': ...,
    'gold_change_pct': ...,

    # === SECTOR-SPECIFIC FEATURES ===
    'sector_return_1d_lag1': sector return yesterday (lag to prevent leakage!),
    'sector_return_1d_lag2': sector return 2 days ago,
    'sector_volatility_20d': ...,
    'sector_volume_ratio': ...,
    'sector_momentum_20d': ...,
    'sector_rsi_14': ...,

    # === INTERACTION FEATURES ===
    'energy_oil_interaction': oil_change_pct * (1 if sector == 'energy' else 0),
    'defense_military_interaction': military_events_count * (1 if sector == 'defense' else 0),
    'airline_oil_interaction': oil_change_pct * (1 if sector == 'airlines' else 0),
    'semi_asia_interaction': asia_conflict * (1 if sector == 'semiconductors' else 0),
    'bank_rate_interaction': fed_funds_rate * (1 if sector == 'banking' else 0),

    # === TARGETS (what we predict) ===
    'sector_return_3d': ETF return over next 3 days (FUTURE — target),
    'sector_return_7d': ETF return over next 7 days (FUTURE — target),
    'sector_direction_3d': 1 if sector_return_3d > 0 else 0 (binary target),
    'sector_direction_7d': 1 if sector_return_7d > 0 else 0 (binary target),
}
```

## 10.2 CRITICAL: Data Leakage Prevention

**This is the #1 mistake in financial ML. Worker models MUST follow these rules:**

1. **Targets are FUTURE returns.** The 3d return target on date `t` is the return from `t+1` to `t+3`. Use `shift(-3)` on return series.

2. **Features must be PAST data only.** All features on date `t` must use data from date `t` or earlier. Never use same-day market returns as features (the market hasn't closed yet when events happen).

3. **Lag market features.** `sector_return_1d_lag1` means the sector return on day `t-1`, used as a feature on day `t`.

4. **Train/test split must be TEMPORAL.** Never use random split. Always:
   ```
   Training:   2016-01-01 to 2023-12-31
   Validation: 2024-01-01 to 2024-12-31
   Test:       2025-01-01 to 2026-03-12
   ```

5. **Rolling features must not look ahead.** Rolling window of 7 days on day `t` means days `t-6` to `t`.

## 10.3 Expected Dimensions

- **Dates:** ~2,500 trading days (10 years)
- **Sectors:** 5
- **Rows:** ~12,500
- **Features:** ~80–100 columns
- **This is a moderate-sized dataset** — perfect for tree-based models (XGBoost, LightGBM)

## 10.4 Output: `training_dataset.parquet`

Save with proper dtypes. Include metadata:
```python
metadata = {
    'created_date': '2026-03-13',
    'date_range': '2016-01-01 to 2026-03-12',
    'sectors': ['energy', 'defense', 'airlines', 'semiconductors', 'banking'],
    'target_columns': ['sector_return_3d', 'sector_return_7d', 'sector_direction_3d', 'sector_direction_7d'],
    'n_features': len(feature_columns),
    'n_samples': len(df),
}
```

---

# 11. Milestone 7 — Exploratory Data Analysis (EDA)

## 11.1 Purpose

Before modeling, understand the data deeply. This prevents wasting time on models that fail due to data issues.

## 11.2 EDA Checklist (All in `06_eda.ipynb`)

### Data Quality
- [ ] Missing value heatmap (per column, per time period)
- [ ] Distribution of each feature (histograms)
- [ ] Outlier detection (IQR method, visualize with box plots)
- [ ] Time series of key features (check for regime changes, trends)

### Target Analysis
- [ ] Distribution of `sector_return_3d` and `sector_return_7d` — are they normally distributed?
- [ ] Class balance of `sector_direction_3d` — is it ~50/50 or skewed?
- [ ] Target by sector — do some sectors have more extreme returns?
- [ ] Autocorrelation of returns — is there momentum or mean reversion?

### Feature-Target Relationships
- [ ] Correlation matrix (Pearson) of top 30 features vs. targets
- [ ] Scatter plots: `military_events_count` vs. `defense sector_return_3d`
- [ ] Scatter plots: `oil_change_pct` vs. `energy sector_return_3d`
- [ ] Scatter plots: `vix` vs. `sector_return_3d` (all sectors)
- [ ] Feature importance from a quick Random Forest (preliminary)

### Temporal Patterns
- [ ] Average sector returns during high-conflict weeks vs. low-conflict weeks
- [ ] Sector returns during VIX spikes (VIX > 30)
- [ ] Event frequency time series — are there seasonal patterns?

### Cross-Sector Analysis
- [ ] Sector correlation matrix — how correlated are sector returns?
- [ ] Which sectors diverge most during geopolitical events?

## 11.3 Key Visualizations to Create

1. **Geopolitical Event Heatmap** — Calendar heatmap showing daily conflict intensity over 10 years
2. **Sector Return Distribution** — Violin plots per sector
3. **Feature Correlation Heatmap** — Top 40 features
4. **Time Series Dashboard** — Multi-panel plot showing events, VIX, oil, and sector returns aligned
5. **Regional Conflict Impact** — Bar chart: average sector returns during regional conflict spikes

---

# 12. Milestone 8 — ML Model Development

## 12.1 Modeling Strategy

### Problem Framing

We're solving TWO problems:

| Problem | Type | Target | Metric |
|---------|------|--------|--------|
| Sector direction | Binary classification | `sector_direction_3d` | Accuracy, F1, AUC-ROC |
| Sector return magnitude | Regression | `sector_return_3d` | MAE, RMSE, R², Directional Accuracy |

**Start with classification** (simpler, more forgiving), then try regression.

### Model Selection

| Model | Why | Priority |
|-------|-----|----------|
| **XGBoost** | Best for tabular data, handles missing values, feature importance built-in | 🥇 Primary |
| **LightGBM** | Faster training, good with large feature sets | 🥈 Secondary |
| **Random Forest** | Good baseline, less prone to overfitting | 🥉 Baseline |
| Logistic Regression | Simple baseline for classification | Baseline only |
| LSTM / Transformer | Time series models — try if tree models plateau | Future phase |

### DO NOT try deep learning first. For this data size (~12,500 samples), tree-based models will almost certainly outperform.

## 12.2 Step-by-Step Implementation

### Create `models/sector_model.py`

1. **`prepare_features(df, feature_cols, target_col)`**
   - Split into X (features) and y (target)
   - Handle any remaining NaN (impute with median for numerical)
   - Create `sector` one-hot encoding (so model knows which sector)

2. **`temporal_train_test_split(df, train_end, val_end)`**
   ```python
   train = df[df['date'] <= train_end]        # 2016–2023
   val = df[(df['date'] > train_end) & (df['date'] <= val_end)]  # 2024
   test = df[df['date'] > val_end]            # 2025–2026
   ```

3. **`train_xgboost_classifier(X_train, y_train, X_val, y_val)`**
   ```python
   params = {
       'objective': 'binary:logistic',
       'eval_metric': 'auc',
       'max_depth': 6,
       'learning_rate': 0.05,
       'n_estimators': 500,
       'subsample': 0.8,
       'colsample_bytree': 0.8,
       'min_child_weight': 5,
       'reg_alpha': 0.1,
       'reg_lambda': 1.0,
       'early_stopping_rounds': 50,
       'random_state': 42,
   }
   ```
   Use early stopping on validation set.

4. **`train_xgboost_regressor(X_train, y_train, X_val, y_val)`**
   Same but with `objective='reg:squarederror'`.

5. **`cross_validate_temporal(df, n_folds=5)`**
   - Implement **TimeSeriesSplit** — expanding window cross-validation
   - Fold 1: Train 2016–2018, Val 2019
   - Fold 2: Train 2016–2019, Val 2020
   - Fold 3: Train 2016–2020, Val 2021
   - Fold 4: Train 2016–2021, Val 2022
   - Fold 5: Train 2016–2022, Val 2023
   - Report mean and std of metric across folds

6. **`hyperparameter_search(X, y, param_grid)`**
   - Use `optuna` for Bayesian hyperparameter optimization
   - Or simple grid search over key params: `max_depth`, `learning_rate`, `n_estimators`
   - Always use temporal CV inside the search

### Create `models/evaluate.py`

1. **`classification_report(y_true, y_pred, y_prob)`**
   - Accuracy, Precision, Recall, F1 (per class and macro)
   - AUC-ROC curve
   - Confusion matrix
   - **Directional accuracy** — does the model predict the right direction?

2. **`regression_report(y_true, y_pred)`**
   - MAE, RMSE, R²
   - Directional accuracy (sign match)
   - IC (Information Coefficient — Spearman rank correlation of predicted vs actual)

3. **`backtest(df, model, start_date, end_date)`**
   - Walk-forward simulation:
     - For each week in the test period:
       - Use all data up to that point to make predictions
       - Record predicted direction and actual return
   - Compute cumulative returns of a strategy that goes long predicted-up sectors
   - Compare against buy-and-hold S&P 500

4. **`feature_importance_analysis(model, feature_names)`**
   - SHAP values (use `shap.TreeExplainer` for XGBoost)
   - Top 20 features bar chart
   - SHAP summary plot (shows feature impact distribution)
   - SHAP dependence plots for top 5 features

## 12.3 What "Good" Looks Like

For geopolitical event prediction of sector movements:

| Metric | Baseline (random) | Acceptable | Good |
|--------|-------------------|------------|------|
| Accuracy (direction) | 50% | 53–55% | 56–60% |
| AUC-ROC | 0.50 | 0.54–0.57 | 0.58–0.65 |
| Directional accuracy | 50% | 53% | 55%+ |
| Backtest Sharpe Ratio | 0 | 0.3–0.5 | 0.5+ |

**Reality check:** Even 55% directional accuracy is very useful in finance. Markets are extremely efficient — small edges are valuable.

## 12.4 Common Pitfalls

- **Overfitting to noise.** Use aggressive regularization. If training accuracy >> validation accuracy, you're overfitting.
- **Lookahead bias.** Triple-check that no future data leaks into features.
- **Transaction costs.** A strategy that trades every day needs higher accuracy to be profitable.
- **Regime changes.** A model trained on 2016–2023 may not work in 2024 if market dynamics changed. This is expected.

---

# 13. Milestone 9 — Stock Ranking System

## 13.1 Concept

After predicting which sectors will move, rank individual stocks within those sectors by expected outperformance.

## 13.2 Stock-Level Features

For each stock, create features:

```python
stock_features = {
    # Relative strength
    'stock_vs_sector_return_20d': stock 20d return - sector 20d return,
    'stock_beta': rolling beta to sector ETF (60-day),
    'stock_volatility_20d': 20-day rolling volatility,
    'stock_volume_ratio': current volume / 20-day avg volume,
    'stock_rsi_14': 14-day RSI,

    # Momentum
    'stock_momentum_5d': 5-day return,
    'stock_momentum_20d': 20-day return,

    # Relative to peers
    'stock_rank_momentum': percentile rank within sector (0–1),
    'stock_rank_volatility': percentile rank within sector (0–1),
}
```

## 13.3 Ranking Model

**Approach: Learning to Rank (LTR)**

Use XGBoost with `objective='rank:pairwise'` — this directly optimizes for ranking quality.

Alternative: Simple scoring model that predicts stock-level returns, then rank by predicted return.

## 13.4 Output

For each predicted sector movement:
```
Date: 2026-03-15
Predicted Sector: Energy (UP, +1.2% expected)
Top Stocks:
  1. XOM  — Score: 0.85, Expected: +1.8%
  2. CVX  — Score: 0.78, Expected: +1.5%
  3. COP  — Score: 0.72, Expected: +1.3%
  ...
Bottom Stocks (potential shorts):
  1. HAL  — Score: 0.23, Expected: -0.5%
  2. SLB  — Score: 0.31, Expected: -0.2%
```

---

# 14. Milestone 10 — Dashboard & Visualization

> **⚠️ UPDATED (Session 7):** Switched from Streamlit to Next.js + Tailwind + Recharts.
> Deployed free on Vercel. GenAI briefings via OpenRouter API.

## 14.1 Tech Stack

- **Next.js 14** (App Router) — React framework with SSR/SSG
- **Tailwind CSS** — utility-first dark theme
- **Recharts** or **Tremor** — interactive financial charts
- **shadcn/ui** — polished card/table/badge components
- **OpenRouter API** — LLM-generated geopolitical briefings
- **Vercel** — free deployment (native Next.js support)

Data: Pre-computed JSON exported from Python → `dashboard/public/data/`

## 14.2 Dashboard Pages

### Page 1: Today's Predictions (`/`)
- Sector heatmap (5 sectors, colour-coded by predicted direction + confidence)
- Top 3 ranked stocks per predicted-up sector
- Model confidence bars
- Mini sparklines showing 30-day sector trends

### Page 2: Geopolitical Briefing (`/briefing`)
- **LLM-generated** daily briefing from OpenRouter (GPT-4o-mini or Claude Haiku)
- Structured: Executive Summary → Key Events → Sector Impact → Risk Level
- SHAP-powered "Why this prediction?" natural language explanation
- Historical briefing archive (static JSON per day)

### Page 3: Backtest Performance (`/backtest`)
- Cumulative P&L chart (model strategy vs S&P 500 buy-and-hold)
- Sharpe ratio, max drawdown, win rate cards
- Sector-by-sector hit rate table
- Monthly returns heatmap

### Page 4: Feature Explorer (`/explorer`)
- Interactive time series: overlay GDELT conflict intensity, VIX, oil, sentiment
- Filter by sector, date range, event type
- Correlation matrix visualisation
- Top-10 features driving today's prediction (SHAP waterfall)

## 14.3 GenAI Integration (OpenRouter)

```python
# utils/llm_utils.py
import httpx, os

OPENROUTER_BASE = "https://openrouter.ai/api/v1/chat/completions"

async def generate_briefing(features: dict, model: str = "openai/gpt-4o-mini") -> str:
    """Generate daily geopolitical briefing from feature snapshot."""
    prompt = f"""You are a geopolitical-financial analyst. Given today's data:
    - Military events: {features['military_events_count']}
    - Sanctions events: {features['sanctions_events_count']}
    - Avg Goldstein: {features['avg_goldstein']:.2f}
    - VIX: {features['vix']:.1f}
    - Oil: ${features['oil_price']:.2f}
    - News sentiment: {features['avg_sentiment']:.3f}

    Write a 3-paragraph executive briefing covering:
    1. What happened geopolitically today
    2. Which sectors are most affected and why
    3. Risk level (Low / Moderate / Elevated / High)"""

    resp = await httpx.AsyncClient().post(
        OPENROUTER_BASE,
        headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}]},
    )
    return resp.json()["choices"][0]["message"]["content"]
```

## 14.4 Deployment

```bash
cd dashboard
npx create-next-app@latest . --typescript --tailwind --app --eslint
npx shadcn-ui@latest init
npm install recharts
# Build and deploy:
vercel deploy --prod  # free tier, custom domain optional
```

Environment variables on Vercel:
- `OPENROUTER_API_KEY` — for briefing generation

---

# 15. API Keys & Secrets Management

## Setup Instructions for Developer

1. Copy `.env.example` to `.env`
2. Fill in your API keys
3. In Python, load with:
   ```python
   from dotenv import load_dotenv
   import os

   load_dotenv()
   api_key = os.getenv("FRED_API_KEY")
   ```
4. **NEVER hardcode API keys in source files**
5. Add `.env` to `.gitignore`

## Priority Order for Getting Keys

1. **FRED** (get first — easiest, most useful, instant approval)
2. **Guardian** (get second — instant approval, important for news data)
3. **MarketAux** (get third — takes a bit longer, useful for financial news)
4. **Polygon** (optional — yfinance works fine for historical data)

---

# 16. Sector & Stock Universe

## Complete Reference

| Sector | ETF | Stocks | Why This Sector |
|--------|-----|--------|----------------|
| Energy | XLE | XOM, CVX, COP, SLB, EOG, MPC, VLO, PSX, OXY, HAL | Direct oil/geopolitical link |
| Defense | ITA | LMT, RTX, NOC, GD, BA, LHX, HII, TXT, LDOS, KTOS | Military conflict → defense spending |
| Airlines | JETS | DAL, UAL, LUV, AAL, ALK, JBLU, SAVE, HA, SKYW, MESA | Oil prices + travel disruption |
| Semiconductors | SOXX | NVDA, AMD, INTC, TSM, AVGO, QCOM, TXN, MU, AMAT, LRCX | China/Taiwan tensions, supply chain |
| Banking | KBE | JPM, BAC, WFC, GS, MS, C, USB, PNC, TFC, SCHW | Interest rates, economic policy |

## Why These Sectors

These 5 sectors were chosen because they have the **strongest theoretical links** to geopolitical events:

- **Energy:** Oil price is the most geopolitically-sensitive commodity. Every Middle East conflict, OPEC decision, or Russian sanction directly impacts energy stocks.
- **Defense:** Military escalation anywhere = more defense contracts. This is one of the most direct geopolitical-financial links.
- **Airlines:** Dual sensitivity — oil prices (cost) + geopolitical stability (demand). War → oil up + travel down → airlines hammered.
- **Semiconductors:** The US-China-Taiwan technology competition makes this sector uniquely sensitive to Asia-Pacific geopolitics.
- **Banking:** Central bank policies, sanctions, and macro shocks all flow through the banking system.

---

# 17. GDELT Column Reference

Complete column mapping for the 61-column GDELT V2 Event export files:

| Index | Column Name | Type | Description |
|-------|-------------|------|-------------|
| 0 | GLOBALEVENTID | int | Unique event identifier |
| 1 | SQLDATE | int | Event date (YYYYMMDD) |
| 2 | MonthYear | int | Month-year (YYYYMM) |
| 3 | Year | int | Year |
| 4 | FractionDate | float | Fractional year (e.g., 2025.1973) |
| 5 | Actor1Code | str | Full CAMEO code for Actor 1 |
| 6 | Actor1Name | str | Name of Actor 1 |
| 7 | Actor1CountryCode | str | 3-letter CAMEO country code |
| 8 | Actor1KnownGroupCode | str | Known group code |
| 9 | Actor1EthnicCode | str | Ethnic code |
| 10 | Actor1Religion1Code | str | Primary religion code |
| 11 | Actor1Religion2Code | str | Secondary religion code |
| 12 | Actor1Type1Code | str | Actor type (GOV, MIL, etc.) |
| 13 | Actor1Type2Code | str | Secondary type |
| 14 | Actor1Type3Code | str | Tertiary type |
| 15 | Actor2Code | str | Full CAMEO code for Actor 2 |
| 16 | Actor2Name | str | Name of Actor 2 |
| 17 | Actor2CountryCode | str | 3-letter CAMEO country code |
| 18 | Actor2KnownGroupCode | str | Known group code |
| 19 | Actor2EthnicCode | str | Ethnic code |
| 20 | Actor2Religion1Code | str | Primary religion code |
| 21 | Actor2Religion2Code | str | Secondary religion code |
| 22 | Actor2Type1Code | str | Actor type |
| 23 | Actor2Type2Code | str | Secondary type |
| 24 | Actor2Type3Code | str | Tertiary type |
| 25 | IsRootEvent | int | 1 if root event, 0 otherwise |
| 26 | EventCode | str | Full CAMEO event code |
| 27 | EventBaseCode | str | Base event code |
| 28 | EventRootCode | str | Root (top-level) event code |
| 29 | QuadClass | int | 1=Verbal Coop, 2=Material Coop, 3=Verbal Conflict, 4=Material Conflict |
| 30 | GoldsteinScale | float | Theoretical impact (-10 to +10) |
| 31 | NumMentions | int | Number of news mentions |
| 32 | NumSources | int | Number of distinct sources |
| 33 | NumArticles | int | Number of articles |
| 34 | AvgTone | float | Average tone of coverage |
| 35 | Actor1Geo_Type | int | Geo type (1=country, 2=state, 3=city, etc.) |
| 36 | Actor1Geo_FullName | str | Full location name |
| 37 | Actor1Geo_CountryCode | str | 2-letter FIPS country code |
| 38 | Actor1Geo_ADM1Code | str | Admin division 1 |
| 39 | Actor1Geo_ADM2Code | str | Admin division 2 |
| 40 | Actor1Geo_Lat | float | Latitude |
| 41 | Actor1Geo_Long | float | Longitude |
| 42 | Actor1Geo_FeatureID | str | GeoNames feature ID |
| 43 | Actor2Geo_Type | int | Geo type |
| 44 | Actor2Geo_FullName | str | Full location name |
| 45 | Actor2Geo_CountryCode | str | 2-letter FIPS country code |
| 46 | Actor2Geo_ADM1Code | str | Admin division 1 |
| 47 | Actor2Geo_ADM2Code | str | Admin division 2 |
| 48 | Actor2Geo_Lat | float | Latitude |
| 49 | Actor2Geo_Long | float | Longitude |
| 50 | Actor2Geo_FeatureID | str | GeoNames feature ID |
| 51 | ActionGeo_Type | int | Geo type |
| 52 | ActionGeo_FullName | str | Full location name |
| 53 | ActionGeo_CountryCode | str | 2-letter FIPS country code |
| 54 | ActionGeo_ADM1Code | str | Admin division 1 |
| 55 | ActionGeo_ADM2Code | str | Admin division 2 |
| 56 | ActionGeo_Lat | float | Latitude |
| 57 | ActionGeo_Long | float | Longitude |
| 58 | ActionGeo_FeatureID | str | GeoNames feature ID |
| 59 | DATEADDED | int | When GDELT processed this (YYYYMMDDHHMMSS) |
| 60 | SOURCEURL | str | URL of source article |

**Note:** The existing `events.csv` uses numeric column headers (0–60) because the raw data has no headers. The pipeline must assign proper names using this mapping.

---

# 18. Risk Register & Fallbacks

| Risk | Impact | Mitigation |
|------|--------|------------|
| GDELT files 404 for old dates | Can't build full 10-year dataset | Use BigQuery for historical data; fallback to shorter date range (3–5 years) |
| yfinance rate-limited or down | Can't fetch market data | Use Polygon as fallback; cache aggressively; download in batches |
| API keys not available immediately | Blocks news/macro pipelines | Use mock data generators; start with GDELT + yfinance (no keys needed) |
| Dataset too small for ML | Model won't learn patterns | Add more sectors; use longer date range; use data augmentation (add noise) |
| Model overfits | Good training accuracy, bad test accuracy | Use regularization; reduce features; increase cross-validation folds |
| GDELT data quality issues | Noisy/wrong event classifications | Filter to IsRootEvent=1; weight by NumMentions; use ensemble of features |
| Market regime changes | Model trained on old data fails on new | Use walk-forward validation; retrain regularly; add regime detection |
| Disk space for raw data | GDELT data is large | Compress to Parquet early; delete raw CSV after processing; use date filters |

---

# 19. Testing Strategy

## Unit Tests

Each pipeline script gets a test file. Use `pytest`.

### `tests/test_gdelt_pipeline.py`
```python
def test_column_assignment():
    """Raw file should get 61 named columns after parsing"""

def test_clean_events_removes_non_root():
    """After cleaning, only IsRootEvent=1 should remain"""

def test_event_classification():
    """EventRootCode '19' should map to 'military'"""

def test_region_assignment():
    """FIPS code 'IR' should map to 'middle_east'"""

def test_no_future_dates():
    """Cleaned events should not have dates beyond END_DATE"""

def test_deduplication():
    """No duplicate GLOBALEVENTID in output"""
```

### `tests/test_feature_engineering.py`
```python
def test_daily_aggregation_one_row_per_day():
    """Output should have exactly one row per date"""

def test_rolling_features_no_lookahead():
    """Rolling 7d average on day t should only use days t-6 to t"""

def test_no_nan_in_output():
    """After imputation, no NaN in feature columns"""
```

### `tests/test_dataset_builder.py`
```python
def test_no_data_leakage():
    """Target column values should be from the FUTURE, not the present"""

def test_temporal_split():
    """No test dates should appear in training set"""

def test_final_shape():
    """Should have n_dates * n_sectors rows"""
```

## Integration Tests
- Run full pipeline on 7 days of data end-to-end
- Verify final training dataset is produced and has correct schema

---

# 20. Coding Standards for Worker Models

## Rules Every Worker Model Must Follow

1. **Always use absolute imports** from the project root:
   ```python
   from config.settings import DATA_DIR, START_DATE
   from config.constants import GDELT_COLUMNS
   ```

2. **Type hints on all function signatures:**
   ```python
   def fetch_prices(tickers: list[str], start_date: date, end_date: date) -> pd.DataFrame:
   ```

3. **Docstrings on all public functions** (Google style):
   ```python
   def clean_events(df: pd.DataFrame) -> pd.DataFrame:
       """Clean raw GDELT events DataFrame.

       Args:
           df: Raw DataFrame with GDELT column names assigned.

       Returns:
           Cleaned DataFrame with proper types and filtered rows.
       """
   ```

4. **Use `loguru` for logging, not `print()`:**
   ```python
   from loguru import logger
   logger.info(f"Downloaded {len(urls)} files")
   logger.warning(f"Missing data for {date}")
   ```

5. **Save all intermediate data as Parquet** (not CSV):
   ```python
   df.to_parquet(path, index=False, engine='pyarrow')
   ```

6. **Always set random seeds:**
   ```python
   RANDOM_SEED = 42
   np.random.seed(RANDOM_SEED)
   ```

7. **Config over hardcoding.** All paths, URLs, date ranges, tickers, sector mappings should come from `config/settings.py` or `config/constants.py`. Never hardcode these values in pipeline scripts.

8. **Idempotent pipelines.** Running the pipeline twice should produce the same result. Check if output files exist before reprocessing. Use `if not path.exists():` guards.

9. **Error handling.** All HTTP requests must have:
   - Timeout (30 seconds)
   - Retry logic (3 retries with exponential backoff)
   - Proper error messages

10. **Memory management.** When processing large GDELT files:
    - Process one file at a time, don't load all into memory
    - Use chunked processing with `pd.read_csv(..., chunksize=10000)` for very large files
    - Delete intermediate DataFrames with `del df; gc.collect()`

---

# Appendix A: Quick Start Sequence — Revised 13-Session Plan

> Updated 2026-03-14. Incorporates GenAI (OpenRouter), Next.js dashboard, and 13-session hard cap.

```
SESSION 1–3: Data Pipelines (GDELT, Market, News, Macro)   ✅ DONE
SESSION 4–5: Macro pipeline, Feature Engineering             ✅ DONE
SESSION 6:   Training Dataset + Full GDELT kickoff           ✅ DONE
SESSION 7:   Quality Fixes (7 weaknesses patched, 167 tests) ✅ DONE

SESSION 8:   GDELT Completion + Full Dataset Rebuild
  - Verify GDELT download (40,175 files)
  - Fix W-006 (GDELT region fallback) + W-008 (trading-day windows)
  - Rebuild events.parquet, aggregated.parquet, training_dataset.parquet
  - Re-run notebooks 01 + 05

SESSION 9:   Baseline Models + Walk-Forward CV
  - models/sector_model.py — Logistic Regression + Ridge baselines
  - models/evaluate.py — accuracy, F1, Sharpe, confusion matrices
  - Walk-forward CV: expanding window, temporal split
  - notebooks/06_baseline_models.ipynb

SESSION 10:  XGBoost/LightGBM + GenAI Integration
  - XGBoost + LightGBM classifiers + regressors
  - Optuna hyperparameter search
  - SHAP feature importance
  - utils/llm_utils.py — OpenRouter: daily briefings, prediction explanations, risk assessment
  - notebooks/07_advanced_models.ipynb

SESSION 11:  Stock Ranker + Backtesting
  - models/stock_ranker.py — rank stocks within predicted-top sector
  - Full walk-forward backtest: paper trade top 3, cumulative P&L, Sharpe
  - notebooks/08_evaluation.ipynb

SESSION 12:  Dashboard Build (Next.js + Tailwind + Recharts)
  - npx create-next-app with TypeScript + Tailwind + App Router
  - shadcn/ui components, dark theme, animated
  - 4 pages: Predictions, Briefing (LLM), Backtest, Explorer
  - API routes for predict + briefing (OpenRouter)

SESSION 13:  Deploy + Final Documentation
  - Deploy to Vercel (free tier)
  - Final README.md with screenshots
  - Close all docs: document.md, SESSION_LOG.md, WEAKNESSES.md
  - Record final metrics
```

---

# Appendix B: Useful GDELT BigQuery Queries

If you need to use BigQuery for historical backfill:

```sql
-- Count events per day for the last 10 years
SELECT SQLDATE, COUNT(*) as event_count
FROM `gdelt-bq.gdeltv2.events`
WHERE SQLDATE >= 20160101 AND SQLDATE <= 20260312
  AND IsRootEvent = 1
GROUP BY SQLDATE
ORDER BY SQLDATE;

-- Get all military events (CAMEO root codes 18, 19, 20)
SELECT *
FROM `gdelt-bq.gdeltv2.events`
WHERE SQLDATE >= 20160101 AND SQLDATE <= 20260312
  AND IsRootEvent = 1
  AND EventRootCode IN ('18', '19', '20')
ORDER BY SQLDATE;

-- Daily aggregated features
SELECT
  SQLDATE,
  COUNT(*) as total_events,
  SUM(CASE WHEN EventRootCode IN ('18','19','20') THEN 1 ELSE 0 END) as military_events,
  SUM(CASE WHEN EventRootCode = '14' THEN 1 ELSE 0 END) as protests,
  SUM(CASE WHEN EventRootCode = '16' THEN 1 ELSE 0 END) as sanctions,
  AVG(GoldsteinScale) as avg_goldstein,
  AVG(AvgTone) as avg_tone,
  SUM(NumMentions) as total_mentions
FROM `gdelt-bq.gdeltv2.events`
WHERE SQLDATE >= 20160101 AND SQLDATE <= 20260312
  AND IsRootEvent = 1
GROUP BY SQLDATE
ORDER BY SQLDATE;
```

---

# Appendix C: Reference Links

| Resource | URL |
|----------|-----|
| GDELT Data Portal | https://www.gdeltproject.org/data.html |
| GDELT 2.0 Event Header | https://www.gdeltproject.org/data/lookups/CSV.header.dailyupdates.txt |
| GDELT Master File List | http://data.gdeltproject.org/gdeltv2/masterfilelist.txt |
| CAMEO Event Codes | https://www.gdeltproject.org/data/lookups/CAMEO.eventcodes.txt |
| CAMEO Goldstein Scale | https://www.gdeltproject.org/data/lookups/CAMEO.goldsteinscale.txt |
| CAMEO Country Codes | https://www.gdeltproject.org/data/lookups/CAMEO.country.txt |
| FIPS Country Codes | https://www.gdeltproject.org/data/lookups/FIPS.country.txt |
| FRED API Docs | https://fred.stlouisfed.org/docs/api/fred/ |
| Guardian API Docs | https://open-platform.theguardian.com/documentation/ |
| yfinance Docs | https://pypi.org/project/yfinance/ |
| XGBoost Docs | https://xgboost.readthedocs.io/ |
| LightGBM Docs | https://lightgbm.readthedocs.io/ |
| SHAP Docs | https://shap.readthedocs.io/ |
| OpenRouter API Docs | https://openrouter.ai/docs |
| Next.js Docs | https://nextjs.org/docs |
| Tailwind CSS Docs | https://tailwindcss.com/docs |
| shadcn/ui Docs | https://ui.shadcn.com/ |
| Recharts Docs | https://recharts.org/en-US/ |
| Vercel Deployment | https://vercel.com/docs |
| Alpaca Markets API | https://docs.alpaca.markets/ |
| Resend Email API | https://resend.com/docs |
| Tavily Search API | https://docs.tavily.com/ |

---

# Milestone 11 — Live Engine + AI Explains + Superstar Polish (Session 13)

> **Added:** 2026-03-16 — Transforms GEOSTOCKS from a static demo into a production-grade trading intelligence tool.

## 11.1 Overview

Session 12 built a beautiful dashboard but it's a static snapshot viewer. Session 13 addresses 6 critical gaps:

| Gap | Fix | Phase |
|-----|-----|-------|
| Stale predictions (March 2 instead of today) | Live data pipeline with daily auto-refresh | A |
| Charts are data-rich but opaque to non-quants | "AI Explains" button on every chart | B |
| No explainability per stock pick | SHAP waterfall per pick | C |
| No real-time verification | Alpaca paper trading integration | D |
| No proactive alerts | Alert engine for sector flips, VIX spikes | E |
| No confidence trust metric | Calibration curve (predicted vs actual) | F |

## 11.2 Phase A — Live Data Pipeline

**File:** `pipelines/live_pipeline.py`

```python
# Pipeline steps (all incremental, not full re-download):
# 1. GDELT: fetch last 7 days of 15-min export files (not full 15-month re-download)
# 2. Guardian: fetch last 7 days of articles via Guardian API
# 3. yFinance: download last 30 days of OHLCV for all 50 tickers
# 4. FRED: pull latest VIX, oil, USD, Fed rate
# 5. Feature engineering: incremental append to aggregated.parquet
# 6. generate_rankings(date=TODAY) → latest_picks (no forward returns needed)
# 7. LLM briefing for today via OpenRouter
# 8. Export dashboard_data.json → dashboard/public/

# Trigger: Vercel cron at 06:00 UTC or manual /api/refresh button
```

**Dashboard integration:**
- Header shows "Last refreshed: 2026-03-16 06:00 UTC" with ↻ Refresh button
- `/api/refresh/route.ts` — triggers live_pipeline (Python subprocess or serverless)

## 11.3 Phase B — AI Explains Button

**File:** `dashboard/src/components/AiExplainButton.tsx`

```
Component: <AiExplainButton chartContext="..." data={...} />

Behaviour:
1. Renders a small "✨ AI Explains" pill in top-right of chart card
2. On click: constructs a data-rich prompt from actual chart values
3. Sends to /api/chat with special flag { explain: true, chartContext, data }
4. LLM returns 2-3 sentence plain-English explanation
5. Displayed in a slide-down card below chart title
6. Cached per-session (don't re-call LLM for same chart)

Chart contexts (13 total):
- BacktestTab: P&L curve, Scatter, Histogram, Radar, Rolling win rate
- PredictionsTab: Confidence bars, Sector cards, Radar, Ranked table
- ModelsTab: Accuracy bars, Excess/hit-rate, 3d-vs-7d radar
- BriefingTab: Risk summary
```

## 11.4 Phase C — SHAP Explainability Per Pick

**Modify:** `models/stock_ranker.py` → `generate_rankings()`

```python
# After ranking, for each pick:
import shap
explainer = shap.TreeExplainer(ensemble.xgb_model)
shap_values = explainer.shap_values(X)
top5_features = sorted(zip(feature_names, shap_values[0]), key=lambda x: abs(x[1]), reverse=True)[:5]
# → [{feature: "military_events_7d_avg", contribution: +0.12, direction: "UP"}]
```

**Dashboard:** PredictionsTab detail panel → horizontal bar chart of top-5 SHAP drivers per pick.

## 11.5 Phase D — Paper Trading (Alpaca)

**File:** `pipelines/paper_trader.py`

- Alpaca Paper Trading API (free, no real money)
- Auto-submit market orders for top-3 picks on each daily refresh
- Auto-close positions after 7 trading days (matching model horizon)
- Track: entry price, current price, unrealized P&L, Sharpe

**Dashboard:** New `PortfolioTab.tsx`:
- Live portfolio value chart (Alpaca API)
- Open positions table with P&L coloring
- Closed trades history
- Running performance vs S&P 500

## 11.6 Phase E — Alert System

**File:** `pipelines/alert_engine.py`

Triggers:
- Sector direction flip (DOWN → UP or UP → DOWN)
- High-conviction pick (confidence > 75%)
- VIX spike > 20% (market stress)
- GDELT military events > 2σ above 30d mean

Delivery: Dashboard toast banner + optional email (Resend API, free 100/day).

## 11.7 Phase F — Confidence Calibration

**Modify:** `models/evaluate.py` → `compute_calibration_curve()`

Bins predictions by confidence (50-55%, 55-60%, ... 75-80%). For each bin: actual hit rate. Output as JSON for dashboard.

**Dashboard:** ModelsTab → reliability diagram (line chart with diagonal = perfect calibration).

---

**End of Plan.**

This document should be treated as the single source of truth for building the GEOSTOCKS system. Every session should start by referencing this plan to determine what to work on next.
