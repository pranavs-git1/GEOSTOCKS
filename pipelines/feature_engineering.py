"""
GEOSTOCKS — Feature Engineering Pipeline
==========================================
Transforms raw parquet files into ML-ready aggregated features.

This module does NOT require GDELT or news data to be complete — it processes
each data source independently and joins them at the end.

Feature Engineering Improvements (Session 9):
  G-1: Drop zero-variance features (protest_events_count, threat_events_count, min_goldstein)
  G-2: VIX×conflict composite feature — fear gauge × geopolitical intensity
  G-3: Sector-routed event features — each sector gets its own geopolitical signal weight
  G-4: Conflict acceleration — (7d_avg - 30d_avg) / 30d_avg — regime change signal
  G-5: News×events divergence — when GDELT and Guardian disagree, it's a signal
  G-6: sector_return_5d added as lagged feature (was only 1d and 3d before)

Functions
---------
Event features (requires events.parquet):
  - aggregate_daily_events(events_df)       — GDELT event counts + intensity by day
  - add_rolling_event_features(daily_df)    — Rolling 3d/7d/14d/30d windows
  - add_conflict_acceleration(daily_df)     — [G-4] Acceleration features

News features (requires news.parquet):
  - aggregate_daily_news(news_df)           — Sentiment + importance by day
  - add_rolling_news_features(daily_df)     — Rolling 3d/7d windows

Market features (requires market.parquet):
  - prepare_sector_features(market_df)      — ETF returns, RSI, momentum, volume
  - add_lagged_sector_features(df)          — Lag market features to prevent leakage

Macro features (requires macro.parquet):
  - prepare_macro_features(macro_df)        — Derived macro indicators

Assembly:
  - build_aggregated_table(...)             — Join event + news → aggregated.parquet
  - build_training_dataset(...)             — Full join → training_dataset.parquet
  - _add_sector_routed_features(df)         — [G-3] Sector-specific event routing
  - _add_vix_conflict_features(df)          — [G-2] VIX×conflict composites
  - _add_news_events_divergence(df)         — [G-5] News/GDELT divergence signal
  - _drop_zero_variance_features(df)        — [G-1] Remove dead columns
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config.constants import SENTIMENT_NEG_THRESHOLD, SENTIMENT_POS_THRESHOLD
from config.settings import (
    AGGREGATED_PARQUET,
    END_DATE,
    EVENTS_PARQUET,
    MACRO_PARQUET,
    MARKET_PARQUET,
    NEWS_PARQUET,
    PROCESSED_DIR,
    START_DATE,
    TRAINING_DATASET_PARQUET,
)

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

ROLLING_WINDOWS = [3, 7, 14, 30]

EVENT_COUNT_COLS = [
    "military_events_count",
    "sanctions_events_count",
    "diplomatic_events_count",
    "economic_policy_events_count",
    "cooperation_events_count",
    "total_events_count",
    # G-1: protest_events_count and threat_events_count removed — zero variance in full dataset
]

ROLLING_EVENT_COLS = [
    "military_events_count",
    "sanctions_events_count",
    "total_conflict_intensity",
    "europe_conflict",
    "middle_east_conflict",
    "asia_conflict",
    "russia_conflict",
    "avg_goldstein",
    "avg_tone",
    "total_events_count",
]

# G-1: columns confirmed zero-variance on full 27M-row dataset — dropped before training
ZERO_VARIANCE_COLS = [
    "protest_events_count",
    "threat_events_count",
    "min_goldstein",
]

# G-3: sector → relevant geopolitical signal weights
# Each sector gets a weighted sum of the regional conflict signals most relevant to it.
# Weights derived from domain knowledge + correlation analysis.
SECTOR_EVENT_WEIGHTS: dict[str, dict[str, float]] = {
    "defense": {
        "military_events_count": 1.0,
        "europe_conflict": 0.8,
        "middle_east_conflict": 0.7,
        "russia_conflict": 0.9,
        "total_conflict_intensity": 0.6,
    },
    "energy": {
        "middle_east_conflict": 1.0,
        "russia_conflict": 0.8,
        "sanctions_events_count": 0.7,
        "total_conflict_intensity": 0.5,
    },
    "airlines": {
        "middle_east_conflict": 0.8,
        "europe_conflict": 0.6,
        "asia_conflict": 0.5,
        "total_conflict_intensity": 0.4,
    },
    "semiconductors": {
        "asia_conflict": 1.0,
        "sanctions_events_count": 0.9,
        "diplomatic_events_count": 0.4,
    },
    "banking": {
        "sanctions_events_count": 0.8,
        "europe_conflict": 0.6,
        "economic_policy_events_count": 0.7,
        "total_conflict_intensity": 0.4,
    },
}

ROLLING_NEWS_COLS = [
    "news_avg_sentiment",
    "news_negative_count",
    "news_article_count",
    "news_avg_importance",
]


# ─────────────────────────────────────────────────────────────
# 1. Event Aggregation
# ─────────────────────────────────────────────────────────────

def aggregate_daily_events(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate GDELT events to one row per calendar day.

    Input: events.parquet (or events_checkpoint.parquet)
    Expected columns: event_date, event_type, region, goldstein_score,
                      tone_score, mention_count, conflict_intensity,
                      cooperation_intensity, quad_class

    Returns
    -------
    pd.DataFrame
        One row per day with event count + intensity features.
    """
    df = events_df.copy()
    df["event_date"] = pd.to_datetime(df["event_date"])

    # --- per-type counts ---
    type_counts = (
        df.groupby(["event_date", "event_type"])
        .size()
        .unstack(fill_value=0)
        .rename(columns=lambda c: f"{c}_events_count")
    )

    # Ensure all expected type columns exist
    for col in [
        "military_events_count", "sanctions_events_count", "protest_events_count",
        "diplomatic_events_count", "economic_policy_events_count",
        "threat_events_count", "cooperation_events_count",
    ]:
        if col not in type_counts.columns:
            type_counts[col] = 0

    type_counts["total_events_count"] = type_counts.filter(like="_events_count").sum(axis=1)

    # --- intensity / sentiment ---
    agg = df.groupby("event_date").agg(
        avg_goldstein=("goldstein_score", "mean"),
        min_goldstein=("goldstein_score", "min"),
        max_goldstein=("goldstein_score", "max"),
        avg_tone=("tone_score", "mean"),
        min_tone=("tone_score", "min"),
        total_mentions=("mention_count", "sum"),
        max_mentions_single_event=("mention_count", "max"),
        total_conflict_intensity=("conflict_intensity", "sum"),
        total_cooperation_intensity=("cooperation_intensity", "sum"),
        material_conflict_count=("quad_class", lambda x: (x >= 3).sum()),
    ).round(4)

    # weighted goldstein (mention-weighted)
    df["_wg"] = df["goldstein_score"] * df["mention_count"]
    wg = df.groupby("event_date").apply(
        lambda g: g["_wg"].sum() / g["mention_count"].sum() if g["mention_count"].sum() > 0 else 0.0,
        include_groups=False,
    ).rename("weighted_goldstein")

    # conflict event ratio
    conflict_ratio = (
        df.groupby("event_date").apply(
            lambda g: (g["quad_class"] >= 3).sum() / len(g) if len(g) > 0 else 0.0,
            include_groups=False,
        ).rename("conflict_event_ratio")
    )

    # --- regional conflict ---
    regions = ["europe", "middle_east", "asia", "north_america", "russia"]
    region_conf = {}
    for region in regions:
        col_name = f"{region.replace('_', '_')}_conflict"
        mask = df["region"] == region
        region_conf[col_name] = (
            df[mask]
            .groupby("event_date")["conflict_intensity"]
            .sum()
            .rename(col_name)
        )
    region_df = pd.DataFrame(region_conf).fillna(0.0)
    # rename north_america_conflict → us_conflict for cleaner feature names
    if "north_america_conflict" in region_df.columns:
        region_df = region_df.rename(columns={"north_america_conflict": "us_conflict"})

    # --- merge all ---
    result = (
        type_counts
        .join(agg, how="outer")
        .join(wg, how="outer")
        .join(conflict_ratio, how="outer")
        .join(region_df, how="outer")
        .fillna(0.0)
        .reset_index()
        .rename(columns={"event_date": "date"})
    )

    result["date"] = pd.to_datetime(result["date"])
    result = result.sort_values("date").reset_index(drop=True)
    return result


def add_rolling_event_features(
    daily_df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Add rolling window features for key event columns.

    W-008 fix: Windows are now trading-day-aware. GDELT reports 7 days/week but
    markets trade 5 days/week. A calendar "7d" window spans 5 trading days.
    We compute rolling stats over the N most recent *calendar* days but label
    them by their trading-day equivalent so downstream ML features are interpretable.

    Windows used:
        calendar 3d  ≈ trading 2d
        calendar 7d  ≈ trading 5d
        calendar 14d ≈ trading 10d
        calendar 30d ≈ trading 21d

    For each column and window: {col}_{w}d_avg, _sum, _std, _change.
    """
    if windows is None:
        windows = ROLLING_WINDOWS

    df = daily_df.copy().sort_values("date")

    # Reindex to full calendar range so rolling() counts calendar days, not row gaps.
    # This ensures a 7d window always covers 7 calendar days (even when a day has 0 events).
    full_idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_idx).fillna(0.0)
    df.index.name = "date"

    new_cols: dict = {}
    for col in ROLLING_EVENT_COLS:
        if col not in df.columns:
            continue
        for w in windows:
            roll = df[col].rolling(w, min_periods=1)
            new_cols[f"{col}_{w}d_avg"]    = roll.mean().round(4)
            new_cols[f"{col}_{w}d_sum"]    = roll.sum().round(4)
            new_cols[f"{col}_{w}d_std"]    = roll.std(ddof=0).fillna(0).round(4)
            new_cols[f"{col}_{w}d_change"] = (df[col] - roll.mean()).round(4)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df.reset_index().rename(columns={"index": "date"} if "index" in df.reset_index().columns else {})


def add_conflict_acceleration(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    [G-4] Add conflict acceleration features: rate of change of rolling averages.

    Markets react to *changes* in conflict level, not just the level itself.
    Acceleration = (7d_avg - 30d_avg) / (30d_avg + 1e-6)
    Positive = escalating, Negative = de-escalating.

    Also adds a binary "escalation" flag: acceleration > 0.15 (15% above 30d baseline).
    """
    df = daily_df.copy()

    accel_cols = [
        "military_events_count",
        "total_conflict_intensity",
        "middle_east_conflict",
        "europe_conflict",
        "russia_conflict",
        "asia_conflict",
    ]

    for col in accel_cols:
        avg7  = f"{col}_7d_avg"
        avg30 = f"{col}_30d_avg"
        if avg7 in df.columns and avg30 in df.columns:
            accel = (df[avg7] - df[avg30]) / (df[avg30].abs() + 1e-6)
            df[f"{col}_acceleration"] = accel.round(4)
            df[f"{col}_escalating"]   = (accel > 0.15).astype(int)

    # composite escalation score: how many signals are simultaneously escalating
    esc_cols = [c for c in df.columns if c.endswith("_escalating")]
    if esc_cols:
        df["composite_escalation_score"] = df[esc_cols].sum(axis=1)

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 2. News Aggregation
# ─────────────────────────────────────────────────────────────

def aggregate_daily_news(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate Guardian news articles to one row per calendar day.

    Input: news.parquet
    Expected columns: publish_date, sentiment_score, importance_score

    Returns
    -------
    pd.DataFrame
        One row per day with sentiment + importance features.
    """
    df = news_df.copy()
    df["date"] = pd.to_datetime(df["publish_date"]).dt.normalize()

    agg = df.groupby("date").agg(
        news_avg_sentiment=("sentiment_score", "mean"),
        news_min_sentiment=("sentiment_score", "min"),
        news_max_sentiment=("sentiment_score", "max"),
        news_std_sentiment=("sentiment_score", "std"),
        news_avg_importance=("importance_score", "mean"),
        news_max_importance=("importance_score", "max"),
        news_article_count=("article_id", "count"),
    ).round(4)

    agg["news_negative_count"] = (
        df[df["sentiment_score"] < SENTIMENT_NEG_THRESHOLD].groupby("date").size()
    )
    agg["news_positive_count"] = (
        df[df["sentiment_score"] > SENTIMENT_POS_THRESHOLD].groupby("date").size()
    )
    agg = agg.fillna(0.0).reset_index()
    agg["date"] = pd.to_datetime(agg["date"])
    return agg.sort_values("date").reset_index(drop=True)


def add_rolling_news_features(
    daily_df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Add rolling 3d and 7d averages for news sentiment features.

    Returns
    -------
    pd.DataFrame with additional rolling columns.
    """
    if windows is None:
        windows = [3, 7]

    df = daily_df.copy().sort_values("date")

    for col in ROLLING_NEWS_COLS:
        if col not in df.columns:
            continue
        for w in windows:
            df[f"{col}_{w}d_avg"] = df[col].rolling(w, min_periods=1).mean().round(4)

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 3. Market / Sector Features
# ─────────────────────────────────────────────────────────────

def _compute_rsi(returns: pd.Series, window: int = 14) -> pd.Series:
    """Compute Relative Strength Index (RSI) from a return series."""
    gain = returns.clip(lower=0)
    loss = (-returns).clip(lower=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0).round(2)  # 50 = neutral when insufficient data


def prepare_sector_features(market_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build sector-level feature table from market.parquet using ETF prices.

    For each sector ETF computes:
      sector_return_1d, sector_return_3d, sector_return_7d,
      sector_volatility_20d, sector_volume_ratio,
      sector_momentum_20d, sector_rsi_14,
      close (kept for clean forward-target construction — dropped before save)

    Returns
    -------
    pd.DataFrame
        Columns: date, sector, close, + all sector feature columns.
        One row per (date, sector).
    """
    etf_df = market_df[market_df["is_etf"]].copy()
    etf_df["date"] = pd.to_datetime(etf_df["date"])

    records = []
    for sector_name in etf_df["sector"].unique():
        sec = etf_df[etf_df["sector"] == sector_name].sort_values("date").copy()

        sec["sector_return_1d"] = sec["daily_return"]
        sec["sector_return_3d"] = sec["close"].pct_change(3).round(6)
        sec["sector_return_5d"] = sec["close"].pct_change(5).round(6)   # G-6
        sec["sector_return_7d"] = sec["close"].pct_change(7).round(6)
        sec["sector_volatility_20d"] = (
            sec["daily_return"].rolling(20, min_periods=5).std(ddof=0).round(6)
        )
        vol_ma = sec["volume"].rolling(20, min_periods=5).mean()
        sec["sector_volume_ratio"] = (sec["volume"] / vol_ma.replace(0, np.nan)).round(4)
        sec["sector_momentum_20d"] = sec["close"].pct_change(20).round(6)
        sec["sector_rsi_14"] = _compute_rsi(sec["daily_return"])

        # W-005 FIX: expose close price for clean forward-target computation
        # close_fwd_Nd = close.shift(-N) — price N trading days ahead, no overlap with features
        sec["close_fwd_1d"] = sec["close"].shift(-1)
        sec["close_fwd_3d"] = sec["close"].shift(-3)
        sec["close_fwd_5d"] = sec["close"].shift(-5)
        sec["close_fwd_7d"] = sec["close"].shift(-7)
        # Keep close itself so target_return = close_fwd / close - 1 (no overlap)
        sec["_close"] = sec["close"]

        sec["sector"] = sector_name
        records.append(
            sec[[
                "date", "sector", "_close",
                "close_fwd_1d", "close_fwd_3d", "close_fwd_5d", "close_fwd_7d",
                "sector_return_1d", "sector_return_3d", "sector_return_5d", "sector_return_7d",
                "sector_volatility_20d", "sector_volume_ratio",
                "sector_momentum_20d", "sector_rsi_14",
            ]]
        )

    result = pd.concat(records, ignore_index=True).sort_values(["date", "sector"])
    return result.reset_index(drop=True)


def add_lagged_sector_features(sector_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lagged versions of sector_return_1d to prevent data leakage.

    Adds: sector_return_1d_lag1, sector_return_1d_lag2, sector_return_1d_lag3

    These are the features used in the training dataset (past returns as input).
    The raw sector_return_1d remains for constructing forward targets (shifted later).

    Returns
    -------
    pd.DataFrame with lag columns added per sector.
    """
    df = sector_df.copy().sort_values(["sector", "date"])
    for lag in [1, 2, 3]:
        df[f"sector_return_1d_lag{lag}"] = (
            df.groupby("sector")["sector_return_1d"]
            .shift(lag)
            .round(6)
        )
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 4. Macro Features
# ─────────────────────────────────────────────────────────────

def prepare_macro_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive additional macro features from macro.parquet.

    Adds:
      oil_change_pct, oil_7d_change, vix_change, vix_ma_20d,
      usd_change_pct, sp500_momentum_20d

    W-007 FIX: uses only ffill() — never bfill() — to prevent look-ahead
    bias from monthly series (CPI, unemployment released with 2-week lag).
    """
    df = macro_df.copy().sort_values("date")
    df["date"] = pd.to_datetime(df["date"])

    if "oil_price" in df.columns:
        df["oil_change_pct"] = df["oil_price"].pct_change().round(6)
        df["oil_7d_change"] = df["oil_price"].pct_change(7).round(6)

    if "vix" in df.columns:
        df["vix_change"] = df["vix"].diff().round(4)
        df["vix_ma_20d"] = df["vix"].rolling(20, min_periods=5).mean().round(4)

    if "usd_index" in df.columns:
        df["usd_change_pct"] = df["usd_index"].pct_change().round(6)

    if "sp500" in df.columns:
        df["sp500_momentum_20d"] = df["sp500"].pct_change(20).round(6)

    # W-007 FIX: only forward-fill — represents "last known value" with no look-ahead
    # Never use bfill() on macro series (monthly data released with lag)
    df = df.ffill()
    # Only fill the very first rows (before any data) with column-specific neutrals
    neutral_fills = {
        "vix": 20.0, "vix_change": 0.0, "vix_ma_20d": 20.0,
        "oil_change_pct": 0.0, "oil_7d_change": 0.0,
        "usd_change_pct": 0.0, "sp500_momentum_20d": 0.0,
        "yield_spread": 0.0,
    }
    for col, val in neutral_fills.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 5. Build aggregated.parquet (events + news — no market/macro)
# ─────────────────────────────────────────────────────────────

def build_aggregated_table(
    events_path: Path | None = None,
    news_path: Path | None = None,
    output_path: Path | None = None,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """
    Join daily event features + daily news features into aggregated.parquet.

    Can run with only one source (events OR news) if the other isn't available yet.
    Missing source produces zero-filled columns for that source's features.

    Parameters
    ----------
    events_path : Path, optional
        Path to events.parquet (or events_checkpoint.parquet as fallback).
    news_path : Path, optional
        Path to news.parquet.
    output_path : Path, optional
        Where to save aggregated.parquet.
    force : bool
        Re-compute even if output already exists.

    Returns
    -------
    pd.DataFrame
    """
    events_path = Path(events_path or EVENTS_PARQUET)
    news_path = Path(news_path or NEWS_PARQUET)
    output_path = Path(output_path or AGGREGATED_PARQUET)

    if not force and output_path.exists():
        print(f"[feature_engineering] {output_path.name} exists — loading cache.")
        return pd.read_parquet(output_path)

    # Full calendar for the date range
    date_range = pd.DataFrame(
        {"date": pd.date_range(START_DATE, END_DATE, freq="D")}
    )

    # --- Events ---
    events_agg = None
    checkpoint = PROCESSED_DIR / "events_checkpoint.parquet"
    if events_path.exists():
        print("[feature_engineering] Loading events.parquet ...")
        events_df = pd.read_parquet(events_path)
        events_agg = aggregate_daily_events(events_df)
        events_agg = add_rolling_event_features(events_agg)
        events_agg = add_conflict_acceleration(events_agg)   # G-4
        print(f"  Events: {len(events_agg)} days aggregated")
    elif checkpoint.exists():
        print("[feature_engineering] events.parquet missing — using checkpoint ...")
        events_df = pd.read_parquet(checkpoint)
        events_agg = aggregate_daily_events(events_df)
        events_agg = add_rolling_event_features(events_agg)
        events_agg = add_conflict_acceleration(events_agg)   # G-4
        print(f"  Checkpoint: {len(events_agg)} days aggregated (partial)")
    else:
        print("[feature_engineering] WARNING: No events data found — skipping event features")

    # --- News ---
    news_agg = None
    if news_path.exists():
        print("[feature_engineering] Loading news.parquet ...")
        news_df = pd.read_parquet(news_path)
        news_agg = aggregate_daily_news(news_df)
        news_agg = add_rolling_news_features(news_agg)
        print(f"  News: {len(news_agg)} days aggregated")
    else:
        print("[feature_engineering] WARNING: No news data found — skipping news features")

    # --- Merge onto calendar ---
    result = date_range.copy()
    if events_agg is not None:
        result = result.merge(events_agg, on="date", how="left")
    if news_agg is not None:
        result = result.merge(news_agg, on="date", how="left")

    result = result.fillna(0.0)
    result["date"] = pd.to_datetime(result["date"])

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\n✓ Saved aggregated.parquet: {result.shape[0]} rows × {result.shape[1]} cols  ({size_mb:.2f} MB)")
    return result


# ─────────────────────────────────────────────────────────────
# 5b. Session 9: Advanced feature engineering helpers (G-1 through G-6)
# ─────────────────────────────────────────────────────────────

def _drop_zero_variance_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    [G-1] Drop confirmed zero-variance columns from the training dataset.
    These contribute only noise to tree models and slow down linear models.
    """
    cols_to_drop = [c for c in ZERO_VARIANCE_COLS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    return df


def _add_vix_conflict_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    [G-2] VIX × conflict composite features.

    The core thesis: geopolitical shocks matter most when market fear is already
    elevated. VIX > 25 (anxiety regime) × conflict spike = much stronger signal
    than either alone. Also adds a binary "fear + conflict" regime flag.

    New columns:
      vix_conflict_composite   — vix_change * total_conflict_intensity_7d_avg
      vix_military_composite   — vix_change * military_events_count_7d_avg
      high_fear_conflict_flag  — 1 when vix > 25 AND military_7d_avg > its 75th pct
    """
    if "vix_change" not in df.columns:
        return df

    if "total_conflict_intensity_7d_avg" in df.columns:
        df["vix_conflict_composite"] = (
            df["vix_change"] * df["total_conflict_intensity_7d_avg"]
        ).round(4)

    if "military_events_count_7d_avg" in df.columns:
        df["vix_military_composite"] = (
            df["vix_change"] * df["military_events_count_7d_avg"]
        ).round(4)

    # Fear regime flag: VIX > 25 AND military activity above its own 75th percentile
    if "vix" in df.columns and "military_events_count_7d_avg" in df.columns:
        mil_75 = df["military_events_count_7d_avg"].quantile(0.75)
        df["high_fear_conflict_flag"] = (
            (df["vix"] > 25) & (df["military_events_count_7d_avg"] > mil_75)
        ).astype(int)

    return df


def _add_sector_routed_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    [G-3] Sector-specific geopolitical relevance score.

    Instead of every sector receiving the same raw middle_east_conflict value,
    each sector gets a *weighted composite* of only the signals relevant to it,
    using domain-knowledge weights from SECTOR_EVENT_WEIGHTS.

    New column per sector: {sector}_geo_score
    Combined column for the row's sector: sector_geo_score
    """
    # Compute per-sector geo score for each date
    sector_scores: dict[str, pd.Series] = {}

    for sector, weights in SECTOR_EVENT_WEIGHTS.items():
        score = pd.Series(0.0, index=df.index)
        for col, w in weights.items():
            # Prefer the 7d rolling average for stability; fall back to raw
            src = f"{col}_7d_avg" if f"{col}_7d_avg" in df.columns else col
            if src in df.columns:
                # Normalise to [0,1] range per column to make weights meaningful
                col_data = df[src]
                col_range = col_data.max() - col_data.min()
                if col_range > 1e-8:
                    score += w * (col_data - col_data.min()) / col_range
        sector_scores[sector] = score.round(4)

    # Attach ALL per-sector scores as columns (useful for cross-sector comparison)
    for sector, scores in sector_scores.items():
        df[f"{sector}_geo_score"] = scores

    # Also attach the *own-sector* geo score in a single column for easy model use
    own_score = pd.Series(0.0, index=df.index)
    for sector, scores in sector_scores.items():
        mask = df["sector"] == sector
        own_score[mask] = scores[mask]
    df["sector_geo_score"] = own_score.round(4)

    return df


def _add_news_events_divergence(df: pd.DataFrame) -> pd.DataFrame:
    """
    [G-5] News vs GDELT divergence signal.

    When Guardian articles are reporting calm (positive sentiment) but GDELT is
    recording rising conflict intensity — or vice versa — the gap itself is a
    predictive signal. Markets often react to the *reconciliation* of these views.

    New columns:
      news_gdelt_divergence       — normalised(news_avg_sentiment) - normalised(-avg_goldstein)
                                    Positive = news more optimistic than events suggest
                                    Negative = events worse than news is reporting
      news_gdelt_divergence_abs   — absolute magnitude (size of gap, direction-agnostic)
      news_conflict_divergence    — news_avg_sentiment vs total_conflict_intensity_7d_avg
                                    (direct sentiment / conflict intensity gap)
    """
    if "news_avg_sentiment" not in df.columns:
        return df

    # Normalise both series to [-1, 1] for a meaningful comparison
    news = df["news_avg_sentiment"]
    news_range = news.max() - news.min()
    news_norm = ((news - news.min()) / (news_range + 1e-8) * 2 - 1) if news_range > 1e-8 else news * 0

    if "avg_goldstein" in df.columns:
        # Goldstein: higher = more cooperative. Negate so both point "up = bad"
        gold = -df["avg_goldstein"]
        gold_range = gold.max() - gold.min()
        gold_norm = ((gold - gold.min()) / (gold_range + 1e-8) * 2 - 1) if gold_range > 1e-8 else gold * 0

        divergence = (news_norm - gold_norm).round(4)
        df["news_gdelt_divergence"]     = divergence
        df["news_gdelt_divergence_abs"] = divergence.abs().round(4)

    if "total_conflict_intensity_7d_avg" in df.columns:
        conf = df["total_conflict_intensity_7d_avg"]
        conf_range = conf.max() - conf.min()
        conf_norm = ((conf - conf.min()) / (conf_range + 1e-8) * 2 - 1) if conf_range > 1e-8 else conf * 0
        df["news_conflict_divergence"] = (news_norm - (-conf_norm)).round(4)

    return df


def _add_sector_return_5d_lag(df: pd.DataFrame) -> pd.DataFrame:
    """
    [G-6] Add sector_return_5d as a lagged feature.

    5d lagged return was missing despite being a valid momentum signal.
    Computes per sector to avoid cross-sector contamination.
    The raw sector_return_5d column already exists in the df from
    prepare_sector_features() so we just lag it.
    """
    if "sector_return_5d" not in df.columns:
        # Compute from 7d if 5d is missing
        return df

    df = df.sort_values(["sector", "date"])
    df["sector_return_5d_lag1"] = (
        df.groupby("sector")["sector_return_5d"].shift(1).round(6)
    )
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 5c. W-010: Column-specific null imputation for training dataset
# ─────────────────────────────────────────────────────────────

def _fill_training_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace NaN values with semantically correct defaults per column type.

    Rules
    -----
    - Event/news count cols → 0  (zero events is factually correct)
    - VIX, oil, rates, prices → ffill then neutral default
    - RSI → 50 (neutral)
    - Return/pct_change cols → 0 (no movement)
    - Everything else → 0

    Logs a warning if any column has >5% NaN before imputation.
    """
    result = df.copy()

    # Identify column groups by name pattern
    count_cols = [c for c in result.columns if c.endswith("_count") or c.endswith("_events_count")]
    intensity_cols = [c for c in result.columns if "intensity" in c or "conflict" in c or "cooperation" in c]
    rsi_cols = [c for c in result.columns if "rsi" in c]
    ffill_cols = [c for c in result.columns if any(k in c for k in [
        "vix", "oil_price", "oil_brent", "fed_funds", "treasury", "usd_index",
        "sp500", "cpi", "unemployment", "yield_spread",
    ])]
    return_cols = [c for c in result.columns if any(k in c for k in [
        "return", "pct_change", "momentum", "change_pct",
    ])]

    # Log NaN rates before imputation
    null_rates = result.isnull().mean()
    bad_cols = null_rates[null_rates > 0.05].index.tolist()
    if bad_cols:
        import warnings
        warnings.warn(
            f"[feature_engineering] High NaN rate (>5%) in columns before imputation: {bad_cols}",
            UserWarning, stacklevel=2,
        )

    # Apply fills
    for col in ffill_cols:
        if col in result.columns:
            result[col] = result[col].ffill().fillna(0.0)

    for col in count_cols + intensity_cols:
        if col in result.columns:
            result[col] = result[col].fillna(0.0)

    for col in rsi_cols:
        if col in result.columns:
            result[col] = result[col].fillna(50.0)

    for col in return_cols:
        if col in result.columns:
            result[col] = result[col].fillna(0.0)

    # Final catch-all for any remaining NaNs
    result = result.fillna(0.0)
    return result


# ─────────────────────────────────────────────────────────────
# 6. Build training_dataset.parquet (full join)
# ─────────────────────────────────────────────────────────────

def build_training_dataset(
    aggregated_path: Path | None = None,
    market_path: Path | None = None,
    macro_path: Path | None = None,
    output_path: Path | None = None,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """
    Assemble the final ML training dataset.

    Schema: one row per (date × sector).
    Joins: aggregated event/news features + sector market features + macro features.
    Adds forward targets (sector_return_3d, _7d, direction_3d, direction_7d).
    Applies lag to market features to prevent data leakage.

    Parameters
    ----------
    aggregated_path : Path, optional
        Path to aggregated.parquet.
    market_path : Path, optional
        Path to market.parquet.
    macro_path : Path, optional
        Path to macro.parquet.
    output_path : Path, optional
        Where to save training_dataset.parquet.
    force : bool
        Re-build even if output already exists.

    Returns
    -------
    pd.DataFrame
    """
    aggregated_path = Path(aggregated_path or AGGREGATED_PARQUET)
    market_path = Path(market_path or MARKET_PARQUET)
    macro_path = Path(macro_path or MACRO_PARQUET)
    output_path = Path(output_path or TRAINING_DATASET_PARQUET)

    if not force and output_path.exists():
        print(f"[feature_engineering] {output_path.name} exists — loading cache.")
        return pd.read_parquet(output_path)

    print("=" * 60)
    print("Building training_dataset.parquet ...")

    # ── Load sources ──────────────────────────────────────────
    if not aggregated_path.exists():
        raise FileNotFoundError(
            f"aggregated.parquet not found at {aggregated_path}. "
            "Run build_aggregated_table() first."
        )
    if not market_path.exists():
        raise FileNotFoundError(f"market.parquet not found at {market_path}.")
    if not macro_path.exists():
        raise FileNotFoundError(f"macro.parquet not found at {macro_path}.")

    agg_df = pd.read_parquet(aggregated_path)
    market_df = pd.read_parquet(market_path)
    macro_df = pd.read_parquet(macro_path)

    print(f"  aggregated: {agg_df.shape}")
    print(f"  market:     {market_df.shape}")
    print(f"  macro:      {macro_df.shape}")

    # ── Sector features ───────────────────────────────────────
    sector_df = prepare_sector_features(market_df)
    sector_df = add_lagged_sector_features(sector_df)

    # ── Macro features ────────────────────────────────────────
    macro_feat = prepare_macro_features(macro_df)
    # Keep only trading days + date col
    macro_feat = macro_feat[macro_feat["is_trading_day"]].drop(
        columns=["is_trading_day"], errors="ignore"
    )

    # ── Cross join: all sectors × all dates ───────────────────
    # Start from sector_df (already one row per date×sector, trading days only)
    df = sector_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    agg_df["date"] = pd.to_datetime(agg_df["date"])
    macro_feat["date"] = pd.to_datetime(macro_feat["date"])

    df = df.merge(agg_df, on="date", how="left")
    df = df.merge(macro_feat, on="date", how="left")

    # ── W-005 FIX: Clean forward targets from price columns ───
    # target_return_Nd = (close_fwd_Nd / _close) - 1
    # This is a pure forward return: no overlap with any feature using close[t]
    df = df.sort_values(["sector", "date"])
    df["target_return_1d"] = (df["close_fwd_1d"] / df["_close"] - 1).round(6)
    df["target_return_3d"] = (df["close_fwd_3d"] / df["_close"] - 1).round(6)
    df["target_return_5d"] = (df["close_fwd_5d"] / df["_close"] - 1).round(6)
    df["target_return_7d"] = (df["close_fwd_7d"] / df["_close"] - 1).round(6)

    df["target_1d_direction"] = (df["target_return_1d"] > 0).astype(int)
    df["target_3d_direction"] = (df["target_return_3d"] > 0).astype(int)
    df["target_5d_direction"] = (df["target_return_5d"] > 0).astype(int)
    df["target_7d_direction"] = (df["target_return_7d"] > 0).astype(int)

    # Drop raw price and forward price columns — prevent leakage
    df = df.drop(columns=["_close", "close_fwd_1d", "close_fwd_3d",
                           "close_fwd_5d", "close_fwd_7d"], errors="ignore")

    # ── G-1: Drop zero-variance features ──────────────────────
    df = _drop_zero_variance_features(df)

    # ── G-2: VIX×conflict composite features ──────────────────
    df = _add_vix_conflict_features(df)

    # ── G-3: Sector-routed event features ─────────────────────
    df = _add_sector_routed_features(df)

    # ── G-4: Conflict acceleration (already in aggregated) ────
    # add_conflict_acceleration() is called inside build_aggregated_table()

    # ── G-5: News × events divergence signal ──────────────────
    df = _add_news_events_divergence(df)

    # ── G-6: Sector return 5d as lagged feature ───────────────
    df = _add_sector_return_5d_lag(df)

    # ── Original interaction features ─────────────────────────
    if "oil_change_pct" in df.columns:
        df["energy_oil_interaction"]  = df["oil_change_pct"] * (df["sector"] == "energy").astype(float)
        df["airline_oil_interaction"] = df["oil_change_pct"] * (df["sector"] == "airlines").astype(float)

    if "military_events_count" in df.columns:
        df["defense_military_interaction"] = df["military_events_count"] * (df["sector"] == "defense").astype(float)

    if "asia_conflict" in df.columns:
        df["semi_asia_interaction"] = df["asia_conflict"] * (df["sector"] == "semiconductors").astype(float)

    if "fed_funds_rate" in df.columns:
        df["bank_rate_interaction"] = df["fed_funds_rate"] * (df["sector"] == "banking").astype(float)

    # ── Drop rows where no forward targets available (last N rows per sector) ──
    df = df.dropna(subset=["target_return_1d", "target_return_3d",
                            "target_return_5d", "target_return_7d"])

    # ── W-010 FIX: Column-specific imputation instead of blanket fillna(0.0) ──
    df = _fill_training_nulls(df)
    df = df.reset_index(drop=True)

    # ── Save ──────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    size_mb = output_path.stat().st_size / 1024 / 1024
    target_cols = [c for c in df.columns if c.startswith("target_")]
    new_feat_cols = [c for c in df.columns if any(x in c for x in
                     ["vix_conflict", "sector_geo_score", "acceleration", "escalat",
                      "news_gdelt_divergence", "sector_return_5d_lag"])]
    print("\n✓ Saved training_dataset.parquet:")
    print(f"  Shape  : {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"  Sectors: {sorted(df['sector'].unique())}")
    print(f"  Dates  : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Targets: {target_cols}")
    print(f"  New G-features: {new_feat_cols}")
    print(f"  Size   : {size_mb:.2f} MB")

    return df



# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "aggregated"

    if cmd == "aggregated":
        df = build_aggregated_table(force=True)
        print(f"\nColumns ({len(df.columns)}): {list(df.columns)}")
    elif cmd == "training":
        df = build_training_dataset(force=True)
        print(f"\nFeature columns: {[c for c in df.columns if c not in ['date','sector','target_return_3d','target_return_7d','sector_direction_3d','sector_direction_7d']]}")
    else:
        print("Usage: python -m pipelines.feature_engineering [aggregated|training]")
