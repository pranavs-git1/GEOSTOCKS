"""
Tests for pipelines/feature_engineering.py
============================================
All tests use synthetic DataFrames — no parquet files or network required.

Classes
-------
- TestAggregateDaily Events    (7 tests)
- TestAddRollingEventFeatures  (5 tests)
- TestAggregateDailyNews       (5 tests)
- TestAddRollingNewsFeatures   (3 tests)
- TestPrepareSectorFeatures    (6 tests)
- TestAddLaggedSectorFeatures  (4 tests)
- TestPrepareMacroFeatures     (5 tests)
- TestBuildAggregatedTable     (5 tests)

Total: 40 tests
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipelines.feature_engineering import (
    add_lagged_sector_features,
    add_rolling_event_features,
    add_rolling_news_features,
    aggregate_daily_events,
    aggregate_daily_news,
    build_aggregated_table,
    prepare_macro_features,
    prepare_sector_features,
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def sample_events_df():
    """Minimal synthetic events DataFrame matching events.parquet schema."""
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for j in range(5):
            rows.append({
                "event_date": d,
                "event_type": ["military", "diplomatic", "sanctions", "cooperation", "threats"][j % 5],
                "region": ["europe", "middle_east", "asia", "north_america", "russia"][j % 5],
                "goldstein_score": float(j - 2),
                "tone_score": float(-j),
                "mention_count": j + 1,
                "conflict_intensity": float(max(0, j - 2)),
                "cooperation_intensity": float(max(0, 2 - j)),
                "quad_class": j % 4 + 1,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def sample_news_df():
    """Minimal synthetic news DataFrame matching news.parquet schema."""
    n = 30
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "article_id": [f"id{i}" for i in range(n)],
        "publish_date": dates,
        "sentiment_score": np.linspace(-0.8, 0.8, n),
        "importance_score": np.linspace(0.1, 0.9, n),
    })


@pytest.fixture
def sample_market_df():
    """Synthetic market.parquet with two ETFs (energy + defense)."""
    dates = pd.date_range("2025-01-02", periods=40, freq="B")  # business days
    rows = []
    for sector, ticker in [("energy", "XLE"), ("defense", "ITA")]:
        close = 100.0
        for d in dates:
            close *= 1 + np.random.uniform(-0.02, 0.02)
            rows.append({
                "date": d,
                "ticker": ticker,
                "sector": sector,
                "is_etf": True,
                "close": round(close, 2),
                "open": round(close * 0.99, 2),
                "high": round(close * 1.01, 2),
                "low": round(close * 0.98, 2),
                "volume": 1_000_000 + np.random.randint(-100_000, 100_000),
                "daily_return": np.random.uniform(-0.02, 0.02),
                "is_trading_day": True,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def sample_macro_df():
    """Synthetic macro.parquet DataFrame."""
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    return pd.DataFrame({
        "date": dates,
        "oil_price": np.linspace(70, 80, 60) + np.random.randn(60),
        "vix": np.linspace(15, 25, 60) + np.random.randn(60),
        "fed_funds_rate": [4.33] * 60,
        "usd_index": np.linspace(120, 118, 60),
        "sp500": np.linspace(5800, 6200, 60),
        "is_trading_day": [i % 7 not in (5, 6) for i in range(60)],
        "yield_spread": [0.4] * 60,
    })


# ─────────────────────────────────────────────────────────────
# TestAggregateDaily Events
# ─────────────────────────────────────────────────────────────

class TestAggregateDailyEvents:
    def test_returns_one_row_per_day(self, sample_events_df):
        result = aggregate_daily_events(sample_events_df)
        assert len(result) == sample_events_df["event_date"].nunique()

    def test_has_date_column(self, sample_events_df):
        result = aggregate_daily_events(sample_events_df)
        assert "date" in result.columns

    def test_has_total_events_count(self, sample_events_df):
        result = aggregate_daily_events(sample_events_df)
        assert "total_events_count" in result.columns
        assert (result["total_events_count"] > 0).all()

    def test_has_military_events_count(self, sample_events_df):
        result = aggregate_daily_events(sample_events_df)
        assert "military_events_count" in result.columns

    def test_has_regional_conflict_columns(self, sample_events_df):
        result = aggregate_daily_events(sample_events_df)
        for col in ["europe_conflict", "middle_east_conflict", "asia_conflict"]:
            assert col in result.columns

    def test_no_negative_event_counts(self, sample_events_df):
        result = aggregate_daily_events(sample_events_df)
        count_cols = [c for c in result.columns if "_events_count" in c]
        assert (result[count_cols] >= 0).all().all()

    def test_date_is_datetime(self, sample_events_df):
        result = aggregate_daily_events(sample_events_df)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])


# ─────────────────────────────────────────────────────────────
# TestAddRollingEventFeatures
# ─────────────────────────────────────────────────────────────

class TestAddRollingEventFeatures:
    def test_adds_7d_avg_for_military(self, sample_events_df):
        daily = aggregate_daily_events(sample_events_df)
        result = add_rolling_event_features(daily, windows=[7])
        assert "military_events_count_7d_avg" in result.columns

    def test_adds_std_columns(self, sample_events_df):
        daily = aggregate_daily_events(sample_events_df)
        result = add_rolling_event_features(daily, windows=[3])
        assert "military_events_count_3d_std" in result.columns

    def test_adds_change_columns(self, sample_events_df):
        daily = aggregate_daily_events(sample_events_df)
        result = add_rolling_event_features(daily, windows=[7])
        assert "military_events_count_7d_change" in result.columns

    def test_row_count_unchanged(self, sample_events_df):
        daily = aggregate_daily_events(sample_events_df)
        result = add_rolling_event_features(daily, windows=[3, 7])
        assert len(result) == len(daily)

    def test_no_nan_in_rolling_cols(self, sample_events_df):
        daily = aggregate_daily_events(sample_events_df)
        result = add_rolling_event_features(daily, windows=[3])
        roll_cols = [c for c in result.columns if "_3d_" in c]
        assert result[roll_cols].isna().sum().sum() == 0


# ─────────────────────────────────────────────────────────────
# TestAggregateDailyNews
# ─────────────────────────────────────────────────────────────

class TestAggregateDailyNews:
    def test_returns_one_row_per_day(self, sample_news_df):
        result = aggregate_daily_news(sample_news_df)
        assert len(result) == sample_news_df["publish_date"].nunique()

    def test_has_required_columns(self, sample_news_df):
        result = aggregate_daily_news(sample_news_df)
        for col in ["date", "news_avg_sentiment", "news_article_count", "news_avg_importance"]:
            assert col in result.columns

    def test_article_count_positive(self, sample_news_df):
        result = aggregate_daily_news(sample_news_df)
        assert (result["news_article_count"] > 0).all()

    def test_sentiment_within_range(self, sample_news_df):
        result = aggregate_daily_news(sample_news_df)
        assert result["news_avg_sentiment"].between(-1.0, 1.0).all()

    def test_date_is_datetime(self, sample_news_df):
        result = aggregate_daily_news(sample_news_df)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])


# ─────────────────────────────────────────────────────────────
# TestAddRollingNewsFeatures
# ─────────────────────────────────────────────────────────────

class TestAddRollingNewsFeatures:
    def test_adds_3d_avg_for_sentiment(self, sample_news_df):
        daily = aggregate_daily_news(sample_news_df)
        result = add_rolling_news_features(daily, windows=[3])
        assert "news_avg_sentiment_3d_avg" in result.columns

    def test_adds_7d_avg(self, sample_news_df):
        daily = aggregate_daily_news(sample_news_df)
        result = add_rolling_news_features(daily, windows=[7])
        assert "news_avg_sentiment_7d_avg" in result.columns

    def test_row_count_unchanged(self, sample_news_df):
        daily = aggregate_daily_news(sample_news_df)
        result = add_rolling_news_features(daily)
        assert len(result) == len(daily)


# ─────────────────────────────────────────────────────────────
# TestPrepareSectorFeatures
# ─────────────────────────────────────────────────────────────

class TestPrepareSectorFeatures:
    def test_returns_one_row_per_date_sector(self, sample_market_df):
        result = prepare_sector_features(sample_market_df)
        assert result.duplicated(["date", "sector"]).sum() == 0

    def test_has_return_columns(self, sample_market_df):
        result = prepare_sector_features(sample_market_df)
        for col in ["sector_return_1d", "sector_return_3d", "sector_return_7d"]:
            assert col in result.columns

    def test_has_rsi_column(self, sample_market_df):
        result = prepare_sector_features(sample_market_df)
        assert "sector_rsi_14" in result.columns

    def test_rsi_between_0_and_100(self, sample_market_df):
        result = prepare_sector_features(sample_market_df)
        assert result["sector_rsi_14"].between(0, 100).all()

    def test_has_volume_ratio_column(self, sample_market_df):
        result = prepare_sector_features(sample_market_df)
        assert "sector_volume_ratio" in result.columns

    def test_sectors_present(self, sample_market_df):
        result = prepare_sector_features(sample_market_df)
        assert set(result["sector"].unique()) == {"energy", "defense"}


# ─────────────────────────────────────────────────────────────
# TestAddLaggedSectorFeatures
# ─────────────────────────────────────────────────────────────

class TestAddLaggedSectorFeatures:
    def test_adds_lag1_column(self, sample_market_df):
        sector_df = prepare_sector_features(sample_market_df)
        result = add_lagged_sector_features(sector_df)
        assert "sector_return_1d_lag1" in result.columns

    def test_adds_lag2_and_lag3(self, sample_market_df):
        sector_df = prepare_sector_features(sample_market_df)
        result = add_lagged_sector_features(sector_df)
        assert "sector_return_1d_lag2" in result.columns
        assert "sector_return_1d_lag3" in result.columns

    def test_lag1_is_shifted_by_one(self, sample_market_df):
        sector_df = prepare_sector_features(sample_market_df)
        result = add_lagged_sector_features(sector_df)
        energy = result[result["sector"] == "energy"].sort_values("date").reset_index(drop=True)
        # row[i].lag1 == row[i-1].return_1d (values are rounded to 6dp in pipeline)
        # Use abs tolerance to handle rounding at 6dp correctly
        assert energy.loc[1, "sector_return_1d_lag1"] == pytest.approx(
            energy.loc[0, "sector_return_1d"], abs=1e-5
        )

    def test_row_count_unchanged(self, sample_market_df):
        sector_df = prepare_sector_features(sample_market_df)
        result = add_lagged_sector_features(sector_df)
        assert len(result) == len(sector_df)


# ─────────────────────────────────────────────────────────────
# TestPrepareMacroFeatures
# ─────────────────────────────────────────────────────────────

class TestPrepareMacroFeatures:
    def test_adds_oil_change_pct(self, sample_macro_df):
        result = prepare_macro_features(sample_macro_df)
        assert "oil_change_pct" in result.columns

    def test_adds_vix_change(self, sample_macro_df):
        result = prepare_macro_features(sample_macro_df)
        assert "vix_change" in result.columns

    def test_adds_vix_ma_20d(self, sample_macro_df):
        result = prepare_macro_features(sample_macro_df)
        assert "vix_ma_20d" in result.columns

    def test_no_nan_in_output(self, sample_macro_df):
        result = prepare_macro_features(sample_macro_df)
        numeric_cols = result.select_dtypes(include="number").columns
        assert result[numeric_cols].isna().sum().sum() == 0

    def test_row_count_unchanged(self, sample_macro_df):
        result = prepare_macro_features(sample_macro_df)
        assert len(result) == len(sample_macro_df)


# ─────────────────────────────────────────────────────────────
# TestBuildAggregatedTable
# ─────────────────────────────────────────────────────────────

class TestBuildAggregatedTable:
    def test_returns_dataframe(self, sample_events_df, sample_news_df, tmp_path):
        events_pq = tmp_path / "events.parquet"
        news_pq = tmp_path / "news.parquet"
        sample_events_df.to_parquet(events_pq)
        sample_news_df.to_parquet(news_pq)

        result = build_aggregated_table(
            events_path=events_pq,
            news_path=news_pq,
            output_path=tmp_path / "agg.parquet",
            force=True,
        )
        assert isinstance(result, pd.DataFrame)

    def test_saves_parquet(self, sample_events_df, sample_news_df, tmp_path):
        events_pq = tmp_path / "events.parquet"
        news_pq = tmp_path / "news.parquet"
        sample_events_df.to_parquet(events_pq)
        sample_news_df.to_parquet(news_pq)
        out = tmp_path / "agg.parquet"

        build_aggregated_table(
            events_path=events_pq, news_path=news_pq,
            output_path=out, force=True,
        )
        assert out.exists()

    def test_has_date_column(self, sample_events_df, tmp_path):
        events_pq = tmp_path / "events.parquet"
        sample_events_df.to_parquet(events_pq)

        result = build_aggregated_table(
            events_path=events_pq,
            news_path=tmp_path / "nonexistent.parquet",
            output_path=tmp_path / "agg.parquet",
            force=True,
        )
        assert "date" in result.columns

    def test_no_nan_in_output(self, sample_events_df, sample_news_df, tmp_path):
        events_pq = tmp_path / "events.parquet"
        news_pq = tmp_path / "news.parquet"
        sample_events_df.to_parquet(events_pq)
        sample_news_df.to_parquet(news_pq)

        result = build_aggregated_table(
            events_path=events_pq, news_path=news_pq,
            output_path=tmp_path / "agg.parquet", force=True,
        )
        assert result.isna().sum().sum() == 0

    def test_loads_cache_when_force_false(self, tmp_path):
        cached = pd.DataFrame({"date": [pd.Timestamp("2025-01-01")], "x": [99]})
        out = tmp_path / "agg.parquet"
        cached.to_parquet(out)

        result = build_aggregated_table(
            events_path=tmp_path / "e.parquet",
            news_path=tmp_path / "n.parquet",
            output_path=out,
            force=False,
        )
        assert result["x"].iloc[0] == 99
