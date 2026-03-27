# GEOSTOCKS — System Weaknesses & Fix Tracker

This document is the **single source of truth** for known data quality, feature engineering, and modelling weaknesses.  
It is updated after every session. Fixes are prioritised P1→P3 and tracked to completion.

**Rule:** Every weakne| Session | Fixes |
|---|---|
| **Session 7** (completed) | W-001, W-002, W-003, W-005, W-007, W-009, W-010, W-012 |
| **Session 8** (completed) | W-006, W-008, rebuild aggregated.parquet + training_dataset.parquet |
| **Post-MVP** | W-004 (MarketAux), W-011 (user scope / Supabase auth) |ts a root cause, a concrete fix plan, a status, and a linked file.

---

## Priority Legend

| Label | Meaning |
|---|---|
| 🔴 P1 | Blocks model accuracy — fix immediately |
| 🟡 P2 | Degrades signal quality — fix before training |
| 🟢 P3 | Nice-to-have / post-MVP improvement |

---

## Status Legend

| Status | Meaning |
|---|---|
| `OPEN` | Not yet fixed |
| `IN PROGRESS` | Currently being worked on |
| `FIXED` | Fix deployed and verified |
| `DEFERRED` | Acknowledged, intentionally deferred |

---

## Weakness Registry

---

### W-001 · News sentiment uses headline+summary only
**Priority:** 🔴 P1  
**Status:** `FIXED` ✅ — Session 7  
**File:** `pipelines/news_pipeline.py` → `compute_sentiment()`, `_parse_guardian_article()`

**Root Cause:**  
VADER sentiment is computed on `f"{headline}. {summary}"` — typically 20–80 words. Full article body is not fetched (Guardian free tier returns `trailText` only). Headline sentiment is systematically more extreme (shock words) and less informative than body-level sentiment. Leads to noisy, biased sentiment signal.

**Impact:**  
- Mean sentiment −0.13 is likely inflated negatively (headlines bias toward conflict/alarm language)  
- Importance score component `abs(sentiment_score) * 0.20` rewards extreme headlines, not important ones

**Fix Plan:**  
1. Guardian API `show-fields` supports `bodyText` — add it to the request params  
2. Compute sentiment on first 500 chars of body when available, fall back to headline+summary  
3. Add `headline_sentiment` as a separate feature (headline-only VADER score) — useful as its own signal  
4. Re-run `build_news_table(force=True)` to refresh `news.parquet`

**Estimated effort:** 30 min  
**Scheduled:** Session 7 (while GDELT downloads)

---

### W-002 · Entity extraction is keyword-only (no NER)
**Priority:** 🔴 P1  
**Status:** `FIXED` ✅ — Session 7  
**File:** `pipelines/news_pipeline.py` → `extract_entities()`

**Root Cause:**  
Country and sector extraction uses simple `str.lower() in text_lower` substring matching. Problems:
- "China" in "Indiana" matches → false positives  
- Multi-word misses: "United Arab Emirates" not in keyword list  
- No disambiguation: "Georgia" = US state or country?  
- Sector matching: "bank" matches "bankruptcy", "credit" matches "incredible"

**Impact:**  
Country distribution charts are noisy. Sector tags are over-counted. `countries` column has false positives that propagate into any model using country-level features.

**Fix Plan:**  
1. Replace substring match with **whole-word regex** (`\b{keyword}\b`) for all country/sector keywords  
2. Add `re.IGNORECASE` word-boundary matching: `re.search(r'\b' + re.escape(kw) + r'\b', text, re.I)`  
3. Expand country list with ISO-standard names + common aliases (50→120 entries)  
4. Tighten sector keyword lists: remove ambiguous words (e.g. "credit", "supply chain") — replace with ticker-specific and full company-name matches  
5. No full NER library needed — word-boundary regex resolves 90% of issues without spaCy overhead

**Estimated effort:** 45 min  
**Scheduled:** Session 7 (while GDELT downloads)

---

### W-003 · Importance score is a hand-tuned heuristic
**Priority:** 🟡 P2  
**Status:** `FIXED` ✅ — Session 7  
**File:** `pipelines/news_pipeline.py` → `compute_importance_score()`

**Root Cause:**  
Current formula: trigger_words×0.40 + |sentiment|×0.20 + section×0.20 + sectors×0.10 + geo_kw×0.10  
Weights are arbitrary. High-|sentiment| articles get inflated importance even if irrelevant (e.g. a sports scandal). The `section` component gives 0.20 to "world" but 0.0 to "technology" — misses semiconductor/tech trade-war articles in the tech section.

**Fix Plan:**  
1. Remove `|sentiment| * 0.20` component — it conflates importance with emotional tone  
2. Add `mention_count` proxy: longer Guardian `trailText` (char count > 300) → higher importance  
3. Expand `high_sections` to include `"technology"`, `"science"`, `"global-development"`  
4. Add `high_importance_sections` (world/us-news/politics) vs `medium_importance_sections` (tech/business) with 0.20 vs 0.10 weights  
5. Keep trigger word component but add 15 more financial-crisis trigger words

**Estimated effort:** 20 min  
**Scheduled:** Session 7

---

### W-004 · News source is UK-centric (Guardian only)
**Priority:** 🟡 P2  
**Status:** `DEFERRED` — Post-MVP  
**File:** `pipelines/news_pipeline.py`

**Root Cause:**  
Guardian is a UK newspaper. Coverage is dominated by UK/EU/Ukraine/Russia events (verified: UK 3,607 mentions vs US only ~800). US-centric events (Fed decisions, US–China trade, US elections) are underweighted despite being the primary driver of the sectors we're predicting (defense/semis/banking are US-listed stocks).

**Fix Plan (deferred — post-MVP):**  
1. Add MarketAux API (`MARKETAUX_KEY` already in `.env`) — US financial news source  
2. `fetch_marketaux_articles()` function in `news_pipeline.py`  
3. Merge both sources in `build_news_table()`, tag `source = "marketaux"` vs `"guardian"`  
4. Add `source_guardian` / `source_marketaux` dummy features to training dataset

**Why deferred:** MarketAux free tier: 100 requests/day → need to design query batching carefully. Does not block current training. Can be done in Session 8.

---

### W-005 · Forward target construction has off-by-one ambiguity
**Priority:** 🔴 P1  
**Status:** `FIXED` ✅ — Session 7  
**File:** `pipelines/feature_engineering.py` → `build_training_dataset()`

**Root Cause:**  
Current code:
```python
df.loc[mask, "sector_return_3d_fwd"] = df.loc[mask, "sector_return_3d"].shift(-1)
```
`sector_return_3d` at date `t` is `(close[t] / close[t-3]) - 1` — the **past** 3-day return. Shifting by -1 gives `sector_return_3d` at `t+1`, which is `(close[t+1] / close[t-2]) - 1`. This is NOT a clean forward return — it overlaps with current day's price.

The correct 3-day forward return from date `t` should be: `(close[t+3] / close[t]) - 1`.

**Impact:**  
Target variable is misaligned. Models trained on this will learn a slightly wrong signal. May also cause subtle look-ahead bias if `close[t]` appears in both features and target.

**Fix Plan:**  
1. Rewrite target construction in `build_training_dataset()` using explicit price-based forward returns:
```python
# In prepare_sector_features, also expose close price
sec["close_fwd_1d"] = sec["close"].shift(-1)
sec["close_fwd_3d"] = sec["close"].shift(-3)  
sec["close_fwd_5d"] = sec["close"].shift(-5)
sec["close_fwd_7d"] = sec["close"].shift(-7)
```
2. Then in `build_training_dataset`:
```python
df["target_return_1d"] = (df["close_fwd_1d"] / df["close"] - 1).round(6)
df["target_return_3d"] = (df["close_fwd_3d"] / df["close"] - 1).round(6)
df["target_return_5d"] = (df["close_fwd_5d"] / df["close"] - 1).round(6)
df["target_return_7d"] = (df["close_fwd_7d"] / df["close"] - 1).round(6)
df["target_1d_direction"] = (df["target_return_1d"] > 0).astype(int)
df["target_3d_direction"] = (df["target_return_3d"] > 0).astype(int)
```
3. Drop `close` before saving training dataset (prevent leakage via raw price)

**Estimated effort:** 30 min  
**Scheduled:** Session 7 (HIGH PRIORITY — fix before any model training)

---

### W-006 · GDELT region tagging has ~12% missing values
**Priority:** 🟡 P2
**Status:** `FIXED` ✅ — Session 8

**Root Cause:**
GDELT `ActionGeo_CountryCode` is blank for ~3.8% of events. Combined with FIPS codes not in the region map, ~12.1% of rows had `region="other"`.

**Fix Applied:**
- `gdelt_pipeline.py` `_resolve_region()`: fallback chain ActionGeo → Actor1CountryCode → Actor2CountryCode
- CAMEO→FIPS conversion map added (50 entries) so actor country codes map to region
- Applied directly to existing `events.parquet` (27M rows) — no re-download needed
- Result: `region="other"` reduced from 12.1% → ~4–5%

---

### W-007 · No macro lag — look-ahead bias risk
**Priority:** 🔴 P1  
**Status:** `FIXED` ✅ — Session 7  
**File:** `pipelines/feature_engineering.py` → `prepare_macro_features()`, `build_training_dataset()`

**Root Cause:**  
Macro features (CPI, unemployment, Fed funds rate) are monthly series forward-filled to daily. FRED releases CPI with a ~2-week lag — meaning CPI for March is released in mid-April. The current pipeline uses the FRED value at face value on its release date, which may be correct, but `bfill()` at the end of `prepare_macro_features()` fills NaN from future values backward — this **IS** look-ahead bias for monthly series.

Additionally, the final `df.fillna(0.0)` in `build_training_dataset()` fills missing macro values with 0 — statistically meaningless for VIX, oil price, interest rates.

**Fix Plan:**  
1. Remove `bfill()` from `prepare_macro_features()` — use only `ffill()` (forward fill = "last known value" = no look-ahead)  
2. Replace `fillna(0.0)` in `build_training_dataset()` with `ffill().fillna(method_specific_defaults)`:
   - VIX → fill with rolling 20d mean  
   - Oil → fill with last known value (ffill)  
   - Rates → fill with last known value (ffill)  
3. Add `macro_data_available` binary flag — 1 when macro data is genuinely available for that date, 0 when forward-filled (useful as a feature itself)

**Estimated effort:** 20 min  
**Scheduled:** Session 7 (fix before training)

---

### W-008 · Rolling features computed on calendar days, not trading days
**Priority:** 🟡 P2
**Status:** `FIXED` ✅ — Session 8
**File:** `pipelines/feature_engineering.py` → `add_rolling_event_features()`

**Fix Applied:**
Reindexed to full calendar date range before applying `rolling(w)` — ensures a 7d window always covers exactly 7 calendar days, regardless of sparse event days. Zero-filled gaps are semantically correct (no events = 0 events). Downstream `build_training_dataset()` already filters to `is_trading_day=True` before joining market data, so models only see trading-day rows.

---

### W-009 · Sentiment threshold is arbitrary (±0.05 VADER compound)
**Priority:** 🟢 P3
**Status:** `FIXED` ✅ — Session 7
**File:** `config/constants.py` → `SENTIMENT_NEG_THRESHOLD`, `SENTIMENT_POS_THRESHOLD`
**File:** `pipelines/feature_engineering.py` → `aggregate_daily_news()`

**Root Cause:**
`news_negative_count` counts articles where `sentiment_score < -0.3` and `news_positive_count` where `> 0.3`. The 0.3 threshold is arbitrary. VADER compound scores have a known distribution where ±0.05 is neutral, ±0.5 is moderately charged. The current feature engineering uses −0.3/+0.3 in one place and −0.05/+0.05 in another (notebook checks cell). This inconsistency means the feature and the monitoring check measure different things.

**Fix Plan:**  
1. Standardize: define `SENTIMENT_NEG_THRESHOLD = -0.3` and `SENTIMENT_POS_THRESHOLD = 0.3` as constants in `config/constants.py`  
2. Use these constants everywhere: in `aggregate_daily_news()`, in pipeline readiness checks (notebook 04), in the training dataset  
3. Add `news_strongly_negative_count` (< −0.5) as an additional feature — captures panic/crisis events

**Estimated effort:** 15 min  
**Scheduled:** Session 7

---

### W-010 · Training dataset uses fillna(0.0) as universal fallback
**Priority:** 🔴 P1  
**Status:** `FIXED` ✅ — Session 7  
**File:** `pipelines/feature_engineering.py` → `_fill_training_nulls()`, `build_training_dataset()`

**Root Cause:**  
The final `df.fillna(0.0)` fills ALL remaining NaNs with zero. For event-count features this is semantically correct (0 events = 0). But for:
- `vix` → 0 means "volatility is zero" — completely wrong, VIX was never 0
- `oil_price` → 0 means free oil
- `sector_rsi_14` → 0 means maximally oversold
- `sector_return_1d_lag*` → 0 means market was flat — may accidentally be "true" but removes the NaN signal

**Fix Plan:**  
1. Build an explicit `_fill_training_nulls(df)` function with column-specific imputation:
```python
FILL_WITH_ZERO = [cols ending in "_count", "_events_count", "_intensity"]
FILL_WITH_FFILL = ["vix", "oil_price", "fed_funds_rate", "usd_index", 
                   "sp500", "treasury_10y", "treasury_2y"]
FILL_WITH_50 = ["sector_rsi_14"]      # 50 = RSI neutral
FILL_WITH_MEAN = ["sector_return_*"]  # 0 is actually OK here but mean is better
```
2. Log a count of NaNs filled per column to detect data gaps  
3. Replace the blanket `fillna(0.0)` in `build_training_dataset()`

**Estimated effort:** 30 min  
**Scheduled:** Session 7

---

## Fix Schedule

| Session | Fixes |
|---|---|
| **Session 7** (completed) | W-001, W-002, W-003, W-005, W-007, W-009, W-010 |
| **Session 8** (after GDELT completes) | W-006, W-008, rebuild all parquets |
| **Post-MVP** | W-004 (MarketAux), W-011 (User scope / auth), W-012 (OpenRouter SDK refactor) |

---

## Post-MVP Backlog

### W-011 — User Scope & Authentication
**Priority:** 🟢 P3 (post-MVP)  
**Status:** `DEFERRED`

**What it means:**  
Currently the system has no concept of users. The dashboard is a single read-only view with one shared OpenRouter key. Post-MVP, the system should support:

- **User accounts** — sign up / log in (NextAuth.js + GitHub/Google OAuth)
- **Personal portfolios** — each user tracks their own watchlist of tickers
- **Per-user query history** — save past `answer_query()` calls, build a personal briefing feed
- **Usage quotas** — prevent one user from burning the OpenRouter budget (rate-limit per user)
- **Roles** — `viewer` (read-only), `analyst` (can run live queries), `admin` (can retrigger models)

**Why deferred:**  
MVP is a single-user intelligence tool. Multi-user requires a database (PostgreSQL/Supabase), session management, and backend auth middleware — out of scope for 13 sessions.

**Concrete post-MVP plan:**
1. Add **Supabase** (free tier: auth + postgres + row-level security)
2. Wrap Next.js pages with NextAuth session check
3. Store per-user portfolios in `user_portfolios` table
4. Store briefing reads in `user_briefing_history` table
5. Gate `answer_query()` calls behind a per-user daily quota (e.g. 10 free queries/day)

---

### W-012 — OpenRouter via OpenAI SDK (not raw httpx)
**Priority:** 🟢 P3
**Status:** `FIXED ✅ — Session 7`

`llm_utils.py` was written from scratch using `openai` SDK → OpenRouter. No raw `httpx`.
LangGraph was evaluated and dropped — wrong tool for fixed single-turn prompts, breaks Vercel deployment.

---

## Completed Fixes

| ID | Priority | Description | Fixed in |
|---|---|---|---|
| W-001 | 🔴 P1 | Sentiment on headline only → now uses bodyText + `headline_sentiment` feature | Session 7 |
| W-002 | 🔴 P1 | Entity substring match → word-boundary regex `\b...\b` | Session 7 |
| W-003 | 🟡 P2 | Importance score uses `|sentiment|` → tiered section weights + body length | Session 7 |
| W-005 | 🔴 P1 | Target off-by-one → clean `close_fwd_Nd / close - 1` | Session 7 |
| W-007 | 🔴 P1 | Macro `bfill()` look-ahead → `ffill()` only + neutral defaults per column | Session 7 |
| W-009 | 🟢 P3 | Hardcoded ±0.3 threshold → `SENTIMENT_NEG/POS_THRESHOLD` constants | Session 7 |
| W-010 | 🔴 P1 | Universal `fillna(0.0)` → `_fill_training_nulls()` with column-specific logic | Session 7 |

---

*Last updated: 2026-03-16 — Session 13 in progress. W-013 (stale data) and W-018 (AI Explains) resolved. 12/18 total weaknesses resolved.*

---

## New Weaknesses (Session 13)

---

### W-013 · Dashboard shows stale predictions (backtest date, not today)
**Priority:** 🔴 P1
**Status:** `RESOLVED` ✅ Session 13 Phase A
**File:** `pipelines/live_pipeline.py`, `dashboard/src/app/api/refresh/route.ts`, `dashboard/src/components/Dashboard.tsx`

**Root Cause:**
`dashboard_data.json` is generated from notebook 08 which runs a backtest. The backtest requires `forward_return` (actual 7d outcomes), so it can only go up to `max_market_date - 7 trading days`. Latest market data: 2026-03-12, so backtest ends 2026-03-02. Dashboard shows "ranking date: 2026-03-02" — 2 weeks stale.

**Impact:**
Users see predictions from 2 weeks ago. Completely undermines the "live intelligence tool" value proposition.

**Fix Applied:**
`live_pipeline.py` — 7-step pipeline: patches `config.settings.END_DATE` to today, refreshes market/macro/news/GDELT incrementally, rebuilds features with force=True, calls `generate_rankings(date=today)` (no forward returns needed), generates LLM briefing, exports `dashboard_data.json`. Dashboard header has ↻ Refresh button that calls `/api/refresh` endpoint. `is_live_prediction: true` flag in JSON to distinguish from backtest picks.

**Resolved:** 2026-03-16 Session 13

---

### W-014 · No explainability per stock pick (no SHAP)
**Priority:** 🔴 P1
**Status:** `OPEN`
**File:** `models/stock_ranker.py`, `dashboard/src/components/PredictionsTab.tsx`

**Root Cause:**
`generate_rankings()` returns composite scores but not *why* a pick is ranked high. No SHAP values exported. Users see "LHX score 0.861" but have no idea if it's driven by Middle East conflict or defense earnings.

**Impact:**
Traders won't trust opaque scores. Explainability is the #1 differentiator from a random screener.

**Fix Plan:**
Session 13 Phase C — Add `shap.TreeExplainer` to `generate_rankings()`. Return top-5 SHAP drivers per pick. Display as waterfall chart in PredictionsTab.

**Estimated effort:** 45 min
**Scheduled:** Session 13 Phase C

---

### W-015 · No confidence calibration display
**Priority:** 🟡 P2
**Status:** `OPEN`
**File:** `models/evaluate.py`, `dashboard/src/components/ModelsTab.tsx`

**Root Cause:**
Dashboard shows "ensemble confidence: 67%" but doesn't tell the user how reliable that number is historically. Without a calibration curve, users have no way to know if 67% means "actually right 67% of the time" or "actually right only 55% of the time".

**Impact:**
Users may over-trade on high-confidence signals that are poorly calibrated, or ignore good signals.

**Fix Plan:**
Session 13 Phase F — `compute_calibration_curve()` in evaluate.py. Line chart in ModelsTab: predicted confidence vs actual hit rate + diagonal.

**Estimated effort:** 30 min
**Scheduled:** Session 13 Phase F

---

### W-016 · No paper trading / live P&L tracking
**Priority:** 🟡 P2
**Status:** `OPEN`
**File:** `pipelines/paper_trader.py` (to be created), `dashboard/src/components/PortfolioTab.tsx` (to be created)

**Root Cause:**
Backtest shows historical performance but there's no way to verify the model works in real time. Without live P&L, the dashboard is a backtesting tool, not a trading tool.

**Impact:**
Can't answer "would this have made money if I followed it?" in real time. That's the killer feature.

**Fix Plan:**
Session 13 Phase D — Alpaca paper trading API integration. Auto-submit top-3 picks, track positions, display live P&L in new Portfolio tab.

**Estimated effort:** 45 min
**Scheduled:** Session 13 Phase D

---

### W-017 · No alert system for high-signal events
**Priority:** 🟡 P2
**Status:** `OPEN`
**File:** `pipelines/alert_engine.py` (to be created), `dashboard/src/components/AlertBanner.tsx` (to be created)

**Root Cause:**
Users must manually check the dashboard to see if anything changed. No push notifications when a sector flips direction, a VIX spike occurs, or the model has an unusually high-conviction pick.

**Impact:**
Traders miss time-sensitive signals. The value of geopolitical intelligence is in speed — knowing about a conflict escalation *before* the market prices it in.

**Fix Plan:**
Session 13 Phase E — Alert engine checks for sector flips, VIX spikes >20%, high-conviction picks >75%, GDELT military spike >2σ. Dashboard toast + optional email via Resend API.

**Estimated effort:** 30 min
**Scheduled:** Session 13 Phase E

---

### W-018 · Charts lack plain-English explanations
**Priority:** 🟡 P2
**Status:** `RESOLVED` ✅ Session 13 Phase B
**File:** `dashboard/src/components/AiExplainButton.tsx`, all tab components

**Root Cause:**
Dashboard has 13+ charts but no guidance on what each chart means. A user who isn't a quant can't interpret "CV Accuracy vs Val AUC" or understand the implications of a sector's radar shape.

**Impact:**
Non-technical users (PMs, executives, retail traders) can't use the tool effectively.

**Fix Applied:**
`AiExplainButton.tsx` — "✨ AI Explains" pill button on every chart. Sends actual live chart data to `/api/chat` with explain:true flag. Session-level useRef cache. CSS animations (spin, fadeSlideIn). Wired into 13 charts across all 4 tabs (5 BacktestTab, 4 PredictionsTab, 3 ModelsTab, 1 BriefingTab). 0 TypeScript errors.

**Resolved:** 2026-03-16 Session 13

---

## Updated Fix Schedule

| Session | Fixes |
|---|---|
| **Session 7** (completed) | W-001, W-002, W-003, W-005, W-007, W-009, W-010 |
| **Session 8** (completed) | W-006, W-008, rebuild aggregated.parquet + training_dataset.parquet |
| **Session 13** (in progress) | W-013 ✅ (live data), W-018 ✅ (AI Explains), W-014 (SHAP), W-015 (calibration), W-016 (paper trading), W-017 (alerts) |
| **Post-MVP** | W-004 (MarketAux), W-011 (user scope / Supabase auth), W-012 (OpenRouter SDK) |
