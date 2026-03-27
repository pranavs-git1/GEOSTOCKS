# Geopolitical Market Int| `models/sector_model.py` | ✅ Complete | SectorModel, temporal_split, walk_forward_cv, train_all_baselines |
| `models/evaluate.py` | ✅ Complete | classification_metrics, regression_metrics, backtest, sector_backtest_summary |
| `models/stock_ranker.py` | ✅ Complete | Stock ranking + full backtest engine |
| `notebooks/08_stock_ranker.ipynb` | ✅ Complete | Rankings, LLM wiring, portfolio backtest |
| GenAI wiring | ✅ Complete | `explain_prediction` + `generate_daily_briefing` live via OpenRouter |
| Tests | ✅ **278/278** | +44 stock_ranker tests |
| Dashboard (Next.js) | ⏳ Session 12 | 4 pages + Vercel deploy |System

## Purpose of this Document

This document describes the architecture and dataset strategy for a geopolitical–financial intelligence system. The goal is to build an AI system that analyzes geopolitical events and predicts their impact on financial markets, particularly sector performance and selected high-impact stocks.

This document serves two roles:

1. **Developer reference** – a technical guide describing what to build and why.
2. **LLM context file** – a structured explanation that allows AI systems to understand the purpose, architecture, and dataset structure of the project.

---

## Current Build Status (as of Session 11 — 2026-03-15)

| Component | Status | Notes |
|---|---|---|
| `market.parquet` | ✅ Complete | 52 tickers, 436 days, 22,672 rows |
| `macro.parquet` | ✅ Complete | 10 FRED series, 436 days |
| `news.parquet` | ✅ Complete | 20,387 articles, 436 days, 100% coverage |
| `events.parquet` | ✅ Complete | 27,178,064 rows, 436 days, W-006 applied |
| `aggregated.parquet` | ✅ Complete | 436 × 219 cols |
| `training_dataset.parquet` | ✅ Complete | 2,140 × 273 cols, 8 targets, 0 nulls |
| Feature Engineering G-1→G-6 | ✅ Complete | Zero-variance drop, VIX×conflict, sector routing, acceleration, news divergence, 5d lag |
| `utils/llm_utils.py` | ✅ Complete | openai SDK → OpenRouter, 4 functions, **wired + tested** |
| `models/sector_model.py` | ✅ Complete | SectorModel, temporal_split, walk_forward_cv, train_all_baselines |
| `models/evaluate.py` | ✅ Complete | classification_metrics, regression_metrics, backtest, sector_backtest_summary |
| `models/xgb_model.py` | ✅ Complete | EnsembleModel (XGB+LGBM+Logistic), Optuna 40-trial tuning, SHAP feature selection |
| `models/stock_ranker.py` | ✅ Complete | 648 lines, 4-dimensional scoring, backtest engine, LLM helpers |
| `notebooks/06_baseline_models.ipynb` | ✅ Complete | Logistic/Ridge baselines, 5-fold CV, backtest |
| `notebooks/07_advanced_models.ipynb` | ✅ Complete | XGBoost/LightGBM ensemble, Optuna, SHAP, backtest vs S&P 500 |
| `notebooks/08_stock_ranker.ipynb` | ✅ Complete | Rankings, LLM explanations, batch briefings, portfolio backtest |
| Tests | ✅ **278/278** | +44 stock_ranker tests added in Session 11 |
| Notebooks | ✅ 01–08 | All on full data, all cells executed |
| `.env` | ✅ Fixed | `OPENROUTER_API_KEY` (was `OPEN_ROUTER_API_KEY`) |
| `data/final/briefings/all.json` | ✅ Generated | 10 weekly briefings, Jan–Mar 2026 |
| Dashboard (Next.js) | ⏳ Session 12 | 4 pages + Vercel deploy |

### Session 11 Stock Ranker Results (7d horizon, weekly rebalance, test period Jan–Mar 2026)

| Sector | Hit Rate | Mean Excess Return | Alpha |
|---|---|---|---|
| Defense | 86.7% | +4.72% | ✅ |
| Semiconductors | 78.0% | +3.40% | ✅ |
| Energy | 92.0% | +2.86% | ✅ |
| Banking | 56.0% | -0.77% | ❌ |
| Airlines | 51.4% | -1.15% | ❌ |

**Overall:** 73.9% hit rate | +2.19% mean excess return | 63.9% positive weeks | Annualised Sharpe 6.64

**Val-set AUC highlights (Nov–Dec 2025):** Defense 7d=0.776, Energy 7d=0.757, Semiconductors 7d=0.731

---

# System Overview

The system aims to transform geopolitical events and macroeconomic signals into structured financial predictions, enhanced by GenAI intelligence.

High-level pipeline:

```
Layer 1 — DATA
  Geopolitical Events (GDELT) + News (Guardian) + Macro (FRED) + Market (yfinance)

Layer 2 — FEATURES
  Feature Engineering → Aggregated Geopolitical Indicators → Training Dataset

Layer 3 — MODELS
  Baseline (Logistic/Ridge) → XGBoost/LightGBM → SHAP Explainability
  → Sector Movement Prediction → Stock Ranking

Layer 4 — GenAI (OpenRouter)
  Daily Geopolitical Briefing (LLM-generated)
  SHAP → Natural Language Explanation ("Why did defense spike?")
  Risk Assessment (Low / Moderate / Elevated / High)

Layer 5 — DASHBOARD (Next.js + Tailwind + Vercel)
  Today's Predictions | LLM Briefing | Backtest Charts | Feature Explorer
```

The system will answer questions such as:

* Which sectors are likely to move due to current geopolitical developments?
* Which specific stocks within those sectors are most likely to benefit or decline?

The architecture intentionally combines:

* structured event datasets
* macroeconomic indicators
* financial market data
* news sentiment

This hybrid approach avoids relying solely on generative AI predictions and instead grounds decisions in historical data.

---

# Phase 1 – Dataset Construction

The first milestone of the project is the creation of a **robust training dataset** that captures relationships between geopolitical events and financial market reactions.

The dataset must integrate multiple data layers:

1. Geopolitical event data
2. News and narrative context
3. Financial market data
4. Macroeconomic indicators
5. Aggregated geopolitical signals

These datasets will be aligned on a daily time scale.

---

# Core Design Principles

## 1. Daily Aggregation Instead of Single Event Attribution

Financial markets often react to multiple events simultaneously. Attempting to map a single market movement to a single event is unreliable.

Instead, the system aggregates events into daily geopolitical indicators such as:

* number of military events
* number of sanctions events
* regional conflict intensity
* diplomacy activity

These aggregated indicators are more stable and statistically meaningful for machine learning.

---

## 2. Sector-First Prediction Strategy

The system predicts **sector movements before individual stocks**.

Reasons:

* sectors react more consistently to macro events
* individual stocks contain company-specific noise
* sector prediction simplifies the modeling problem

Stock prediction is handled later by ranking stocks within predicted sectors.

---

## 3. Event Windows Instead of Exact Timestamps

Markets do not react instantly to events. Reactions often occur within a time window.

The dataset will capture returns across multiple windows:

* 1 day
* 3 days
* 7 days

These windows form the prediction targets.

---

# Data Sources

The system relies exclusively on API-based data ingestion where possible.

## Geopolitical Event Data

Primary dataset:

GDELT (Global Database of Events, Language and Tone)

Provides:

* global political events
* actor relationships
* event classification
* tone and intensity scores

Important fields:

* SQLDATE
* EventCode
* GoldsteinScale
* Actor country codes
* Mention counts
* Average tone

This dataset provides the backbone of geopolitical event detection.

---

## News and Narrative Context

News APIs provide narrative context and sentiment signals.

Used to extract:

* article sentiment
* geopolitical narratives
* company mentions

Primary sources:

* Guardian API
* MarketAux

News features help capture market psychology and narrative momentum.

---

## Financial Market Data

Market APIs provide historical and real-time price information.

Primary provider:

Polygon

Alternative providers:

* Alpha Vantage
* Yahoo Finance

Collected fields:

* open price
* close price
* volume
* volatility

Derived metrics include sector returns and volatility indicators.

---

## Macroeconomic Data

Macroeconomic variables help capture global financial conditions.

Primary dataset:

Federal Reserve Economic Data (FRED)

Key indicators:

* oil prices
* VIX volatility index
* interest rates
* treasury yields
* inflation
* USD index

These features help explain macro-driven market movements.

---

# Dataset Schema

The dataset architecture uses several structured tables.

---

## Table: Events

Stores raw geopolitical events.

Fields:

* event_id
* event_time
* event_date
* event_type
* actor1_country
* actor2_country
* region
* latitude
* longitude
* goldstein_score
* tone_score
* mention_count
* source_count

Derived features:

* conflict_intensity
* cooperation_intensity

---

## Table: News Articles

Stores news articles and metadata.

Fields:

* article_id
* publish_time
* source
* headline
* summary
* url
* sentiment_score
* importance_score
* entities
* countries
* companies

---

## Table: Market Prices

Stores financial market data.

Fields:

* date
* ticker
* sector
* open
* high
* low
* close
* volume
* market_cap

Derived metrics:

* daily_return
* 3d_return
* 7d_return
* volatility

---

## Table: Macro Indicators

Stores macroeconomic indicators.

Fields:

* date
* oil_price
* vix
* interest_rate
* inflation
* usd_index
* gold_price
* treasury_yield

---

## Table: Aggregated Event Features

Daily aggregated geopolitical signals.

Fields:

* date
* military_events_count
* sanctions_events_count
* protest_events_count
* diplomatic_events_count
* economic_policy_events

Regional indicators:

* europe_conflict
* middle_east_conflict
* asia_conflict
* us_conflict

Derived features:

* 3_day_conflict_average
* 7_day_conflict_average
* 30_day_conflict_average

---

## Table: Training Dataset

Final dataset used for model training.

Fields:

* date
* sector

Event indicators:

* military_events_count
* sanctions_count
* protest_count

Regional indicators:

* europe_conflict
* middle_east_conflict
* asia_conflict

Macro features:

* oil_price
* vix
* interest_rate

Market indicators:

* sector_volume
* sector_volatility

Targets:

* sector_return_3d
* sector_return_7d
* sector_direction

---

# Data Pipeline Architecture

The dataset will be generated using automated ingestion pipelines.

Pipeline stages:

1. Event ingestion
2. News ingestion
3. Market data ingestion
4. Macro data ingestion
5. Feature engineering
6. Daily aggregation
7. Training dataset generation

Workflow:

APIs
→ Raw Data Tables
→ Feature Engineering
→ Aggregated Signals
→ Training Dataset

---

# Storage Strategy

Two storage layers will be used.

Operational database:

PostgreSQL

Stores structured tables:

* events
* news
* macro
* market
* aggregated features

Data lake:

Parquet files

Used for long-term historical storage and efficient analytics.

---

# Initial System Scope

To reduce complexity, the first version focuses on:

* 5 market sectors: Energy, Defense, Airlines, Semiconductors, Banking
* 52 stocks (sector ETFs + top names per sector)
* 15 months of historical data (Jan 2025 → Mar 2026)
* ~2,140 training samples at sector × day granularity

---

# Actual Dataset Statistics (as of 2026-03-14)

## market.parquet
- 52 tickers, 436 trading days, 22,672 rows
- Sectors: airlines (7), semiconductors (10), defense (10), banking (10), energy (10), ETFs (5)
- Defense +72.4% total return, Semiconductors +99.5%, Airlines −17.8%

## macro.parquet
- 10 FRED series, 436 days, 0.03 MB
- WTI oil mean $65.57, VIX mean 18.9 (max 52.3 on 2025-04-08), S&P 500 mean 6325

## news.parquet
- 20,387 articles, 436 days, 4.68 MB
- 100% daily coverage, 23 geopolitical queries matched
- Sentiment: 54.4% negative / 35.8% positive (mean −0.13)
- Top countries: UK, EU, Ukraine, Russia; Israel most negative (−0.40)

## events_checkpoint.parquet (partial)
- 4,596,907 rows, 247 MB covering Jan 1–27 2025
- Full events.parquet expected: ~200M rows, ~2 GB
- GDELT fields: actor countries, event codes, Goldstein scores, tone, mention counts

## training_dataset.parquet — Session 9 Final
- **2,140 rows × 273 columns**, 1.24 MB
- Date range: 2025-01-02 → 2026-03-05 (5 sectors × 428 trading days)
- **Feature groups:**
  - Event features: 179 (GDELT type counts + rolling 3/7/14/30d × 4 stats)
  - News features: 20 (Guardian sentiment, importance, rolling averages)
  - Market features: 12 (return 1/3/5/7d, RSI-14, vol-20d, momentum-20d, lags 1-3)
  - Macro features: 23 (VIX, oil, USD, S&P500, treasury yields, CPI, fed funds)
  - Interaction features: 5 (sector-specific macro×event products)
  - **G-features (Session 9): 26** — see below
- **8 targets:** `target_return_1d/3d/5d/7d` + `target_1d/3d/5d/7d_direction`
- **0 nulls**

### Session 9 Feature Engineering Improvements (G-1 → G-6)

| ID | Feature(s) | What it does |
|---|---|---|
| G-1 | Dropped `protest_events_count`, `threat_events_count`, `min_goldstein` | Remove confirmed zero-variance cols — no signal, only noise |
| G-2 | `vix_conflict_composite`, `vix_military_composite`, `high_fear_conflict_flag` | VIX change × conflict intensity — shocks matter more when fear is already elevated |
| G-3 | `{sector}_geo_score`, `sector_geo_score` | Sector-routed weighted geopolitical relevance score — defense weights russia/military, energy weights middle_east/oil, etc. |
| G-4 | `{signal}_acceleration`, `{signal}_escalating`, `composite_escalation_score` | Rate-of-change signal: (7d_avg − 30d_avg)/30d_avg — markets react to escalation, not just level |
| G-5 | `news_gdelt_divergence`, `news_conflict_divergence` | Gap between Guardian sentiment and GDELT conflict level — divergence predicts reconciliation moves |
| G-6 | `sector_return_5d_lag1` | 5-day lagged momentum was missing; now included alongside 1d/3d lags |

**Strongest new signals (|r| with target_3d_direction):**
`banking_geo_score` (0.106), `airlines_geo_score` (0.086), `energy_geo_score` (0.086), `middle_east_conflict_acceleration` (0.076)

---

# Expected Outcomes

The dataset will enable models to learn patterns such as:

* geopolitical conflict increasing energy prices
* military escalation benefiting defense companies
* supply chain tensions affecting semiconductor firms

By combining event data, macro indicators, and market responses, the system can generate probabilistic predictions for sector movements.

---

# Next Development Phases (Revised — 13-Session Plan)

| Session | Phase | Focus |
|---------|-------|-------|
| 1–7 | Phase 1 — Data | ✅ All pipelines built, 167 tests, quality fixes done |
| 8 | Phase 1b — Rebuild | GDELT completion, rebuild all parquets, fix W-006/W-008 |
| 9 | Phase 2 — Baselines | Logistic Regression + Ridge, walk-forward CV |
| 10 | Phase 3 — Production Models | XGBoost/LightGBM + SHAP + GenAI integration (OpenRouter) |
| 11 | Phase 4 — Stock Ranker | Rank stocks within predicted sectors, full backtest |
| 12 | Phase 5 — Dashboard | Next.js + Tailwind + Recharts, 4 pages, LLM briefings |
| 13 | Phase 6 — Deploy | Vercel (free), final docs, metrics recording |

### GenAI Integration (via OpenRouter) — `utils/llm_utils.py` ✅ Built

**SDK:** `openai` Python SDK pointed at `https://openrouter.ai/api/v1` (fully compatible).
**Why not LangGraph:** We have 4 fixed, single-turn prompts — no loops, no tool-calling, no agent state needed. LangGraph adds 300 MB of deps and breaks Vercel deployment. Dropped.

**4 functions, zero calls at page load:**

| Function | Input | Output | When called |
|---|---|---|---|
| `generate_daily_briefing()` | Feature snapshot dict | Markdown: Summary + Sector Impact + Risk Level | Once/day at batch time |
| `explain_prediction()` | SHAP top-5 values | 2–3 sentence plain-English "why" | Once per sector at batch time |
| `extract_risk_from_briefing()` | Briefing text | `{"level": "Elevated", "reason": "..."}` | Zero API calls — parses existing briefing |
| `answer_query()` | User question + context | Analyst reply (markdown) | Live, only when user types |

**Static deployment strategy:**
All batch outputs saved to `data/final/briefings/all.json` before deploy. Next.js reads static JSON — zero API calls on page load. Only `answer_query()` hits OpenRouter live.

**Cost:** < $0.01/day (6 guaranteed calls × gpt-4o-mini pricing).

### Dashboard Tech Stack
- **Next.js 14** (App Router) + **TypeScript**
- **Tailwind CSS** (dark theme, professional)
- **Recharts** / **Tremor** for financial charts
- **shadcn/ui** for polished components
- **Vercel** for free deployment

---

# Summary

This system transforms geopolitical and macroeconomic signals into structured financial predictions.

The primary focus of the first development phase is building a reliable dataset that integrates:

* global events
* news sentiment
* macroeconomic indicators
* financial market reactions

A well-structured dataset ensures that later machine learning models are trained on meaningful and consistent signals rather than noisy correlations.
