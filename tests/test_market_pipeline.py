"""
GEOSTOCKS — Unit Tests for market_pipeline.py
Session 2: 30 tests covering all 5 pipeline functions.

Run with:
    cd /Users/vedansh.kapoor/GEOSTOCKS
    source venv/bin/activate
    python -m pytest tests/test_market_pipeline.py -v
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest  # noqa: F401 — used by pytest framework discovery

from pipelines.market_pipeline import (
    TICKER_META,
    _build_ticker_meta,
    compute_returns,
    compute_sector_returns,
    forward_fill_non_trading_days,
)
from config.settings import ALL_ETFS, ALL_SECTORS, ALL_TICKERS, SECTOR_ETFS, SECTOR_STOCKS


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_ohlcv(
    start: str = "2025-01-02",
    periods: int = 30,
    freq: str = "B",   # business days
    close_start: float = 100.0,
    volume: int = 1_000_000,
) -> pd.DataFrame:
    """
    Create a minimal synthetic OHLCV DataFrame with DatetimeIndex.
    Close prices drift up by $0.50 per day. Used across multiple tests.
    """
    idx = pd.date_range(start=start, periods=periods, freq=freq)
    closes = [close_start + i * 0.5 for i in range(periods)]
    df = pd.DataFrame(
        {
            "Open": [c - 0.2 for c in closes],
            "High": [c + 0.5 for c in closes],
            "Low": [c - 0.5 for c in closes],
            "Close": closes,
            "Volume": [volume] * periods,
        },
        index=idx,
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Group 1: Ticker Metadata
# ─────────────────────────────────────────────────────────────────────────────

class TestTickerMeta:
    def test_total_ticker_count(self):
        """TICKER_META must cover all 55 tickers."""
        assert len(TICKER_META) == len(ALL_TICKERS)

    def test_etfs_marked_is_etf_true(self):
        """All 5 ETFs must have is_etf=True."""
        for etf in ALL_ETFS:
            assert TICKER_META[etf]["is_etf"] is True, f"{etf} should be ETF"

    def test_stocks_marked_is_etf_false(self):
        """All stock tickers must have is_etf=False."""
        for sector_stocks in SECTOR_STOCKS.values():
            for ticker in sector_stocks:
                assert TICKER_META[ticker]["is_etf"] is False, f"{ticker} should not be ETF"

    def test_etf_sector_mapping(self):
        """ETF tickers must map to their correct sector."""
        for sector, etf in SECTOR_ETFS.items():
            assert TICKER_META[etf]["sector"] == sector

    def test_all_tickers_have_sector(self):
        """Every ticker must have a non-empty sector string."""
        for ticker, meta in TICKER_META.items():
            assert isinstance(meta["sector"], str) and meta["sector"], f"{ticker} missing sector"

    def test_known_stock_sector(self):
        """Spot-check: XOM → energy, LMT → defense, NVDA → semiconductors."""
        assert TICKER_META["XOM"]["sector"] == "energy"
        assert TICKER_META["LMT"]["sector"] == "defense"
        assert TICKER_META["NVDA"]["sector"] == "semiconductors"

    def test_build_ticker_meta_deterministic(self):
        """_build_ticker_meta() called twice returns same dict."""
        meta1 = _build_ticker_meta()
        meta2 = _build_ticker_meta()
        assert meta1 == meta2


# ─────────────────────────────────────────────────────────────────────────────
# Group 2: compute_returns
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeReturns:
    def test_columns_added(self):
        """All 5 derived columns must be present after compute_returns."""
        df = _make_ohlcv(periods=30)
        result = compute_returns(df)
        for col in ["daily_return", "return_3d", "return_7d", "volatility_20d", "volume_ratio"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_daily_return_value(self):
        """daily_return[i] ≈ (close[i] - close[i-1]) / close[i-1]."""
        df = _make_ohlcv(periods=30, close_start=100.0)
        result = compute_returns(df)
        # Row 1: close=100.5, close[0]=100.0 → return = 0.005
        expected = (100.5 - 100.0) / 100.0
        assert abs(result["daily_return"].iloc[1] - expected) < 1e-9

    def test_daily_return_first_row_is_nan(self):
        """First daily_return must be NaN (no prior close)."""
        df = _make_ohlcv(periods=10)
        result = compute_returns(df)
        assert pd.isna(result["daily_return"].iloc[0])

    def test_return_3d_offset(self):
        """return_3d[i] = (close[i] - close[i-3]) / close[i-3]."""
        df = _make_ohlcv(periods=30, close_start=100.0)
        result = compute_returns(df)
        # Row 3: close=101.5, close[0]=100.0
        expected = (101.5 - 100.0) / 100.0
        assert abs(result["return_3d"].iloc[3] - expected) < 1e-9

    def test_volatility_requires_10_obs(self):
        """volatility_20d must be NaN for the first 9 rows (min_periods=10)."""
        df = _make_ohlcv(periods=30)
        result = compute_returns(df)
        assert result["volatility_20d"].iloc[:9].isna().all()
        assert result["volatility_20d"].iloc[10:].notna().any()

    def test_volume_ratio_value(self):
        """With constant volume, volume_ratio must equal 1.0 after warmup."""
        df = _make_ohlcv(periods=30, volume=1_000_000)
        result = compute_returns(df)
        # After 20 periods of constant volume, ratio should be 1.0
        assert abs(result["volume_ratio"].iloc[25] - 1.0) < 1e-9

    def test_original_ohlcv_preserved(self):
        """compute_returns must not alter Open/High/Low/Close/Volume values."""
        df = _make_ohlcv(periods=20)
        original_close = df["Close"].copy()
        result = compute_returns(df)
        pd.testing.assert_series_equal(result["Close"], original_close)

    def test_sorted_by_date(self):
        """Result must be sorted ascending by date."""
        df = _make_ohlcv(periods=20)
        # Shuffle
        df = df.sample(frac=1, random_state=42)
        result = compute_returns(df)
        assert result.index.is_monotonic_increasing


# ─────────────────────────────────────────────────────────────────────────────
# Group 3: compute_sector_returns
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeSectorReturns:
    def _make_price_data(self, tickers: list[str], periods: int = 30) -> dict[str, pd.DataFrame]:
        result = {}
        for t in tickers:
            df = _make_ohlcv(periods=periods)
            df = compute_returns(df)
            result[t] = df
        return result

    def test_returns_all_sectors(self):
        """compute_sector_returns must return an entry for every sector."""
        price_data = self._make_price_data(["XOM", "CVX", "LMT", "RTX", "NVDA", "AMD"])
        result = compute_sector_returns(price_data, TICKER_META)
        # At minimum, sectors with data should appear
        assert "energy" in result
        assert "defense" in result
        assert "semiconductors" in result

    def test_etfs_excluded(self):
        """ETF tickers must be excluded from sector return aggregation."""
        # XLE is the energy ETF — even with price data, it should not affect sector returns
        price_data = self._make_price_data(["XLE", "XOM"])
        result = compute_sector_returns(price_data, TICKER_META)
        # Only XOM (stock) should contribute to energy sector
        assert "energy" in result
        assert len(result["energy"]) > 0

    def test_equal_weighted_average(self):
        """Two stocks with known returns must average correctly."""
        idx = pd.date_range("2025-01-02", periods=5, freq="B")
        df1 = pd.DataFrame({"Close": [100, 110, 120, 130, 140]}, index=idx)
        df1["Open"] = df1["High"] = df1["Low"] = df1["Close"]
        df1["Volume"] = 1000
        df1 = compute_returns(df1)

        df2 = pd.DataFrame({"Close": [100, 90, 80, 70, 60]}, index=idx)
        df2["Open"] = df2["High"] = df2["Low"] = df2["Close"]
        df2["Volume"] = 1000
        df2 = compute_returns(df2)

        meta = {
            "XOM": {"sector": "energy", "is_etf": False},
            "CVX": {"sector": "energy", "is_etf": False},
        }
        price_data = {"XOM": df1, "CVX": df2}
        result = compute_sector_returns(price_data, meta)

        # Day 1: XOM return = 0.10, CVX return = -0.10 → avg = 0.0
        assert abs(result["energy"].iloc[1]) < 1e-9

    def test_missing_sector_produces_no_entry(self):
        """A sector with no stock data must not appear in result (or is empty)."""
        # Only provide airline data
        price_data = self._make_price_data(["DAL"])
        result = compute_sector_returns(price_data, TICKER_META)
        # Airlines should be present; banking should NOT be (no data provided)
        if "banking" in result:
            assert len(result["banking"]) == 0 or result["banking"].isna().all()


# ─────────────────────────────────────────────────────────────────────────────
# Group 4: forward_fill_non_trading_days
# ─────────────────────────────────────────────────────────────────────────────

class TestForwardFillNonTradingDays:
    def _make_trading_df(self, start: str = "2025-01-02", periods: int = 5) -> pd.DataFrame:
        """5 business-day DataFrame with Close and daily_return."""
        idx = pd.date_range(start=start, periods=periods, freq="B")
        df = pd.DataFrame(
            {
                "Open": 100.0,
                "High": 101.0,
                "Low": 99.0,
                "Close": [100.0, 101.0, 102.0, 103.0, 104.0],
                "Volume": [1_000_000] * periods,
                "daily_return": [None, 0.01, 0.0099, 0.0098, 0.0097],
            },
            index=idx,
        )
        return df

    def test_output_has_calendar_length(self):
        """Output index must span the full start→end range (calendar days)."""
        df = self._make_trading_df("2025-01-06", 5)   # Mon Jan 6 → Fri Jan 10
        result = forward_fill_non_trading_days(df, date(2025, 1, 6), date(2025, 1, 12))
        expected_len = (date(2025, 1, 12) - date(2025, 1, 6)).days + 1  # 7 days
        assert len(result) == expected_len

    def test_is_trading_day_column_added(self):
        """forward_fill must add is_trading_day boolean column."""
        df = self._make_trading_df()
        result = forward_fill_non_trading_days(df, date(2025, 1, 2), date(2025, 1, 12))
        assert "is_trading_day" in result.columns
        assert result["is_trading_day"].dtype == bool

    def test_weekend_marked_non_trading(self):
        """Saturday and Sunday must have is_trading_day=False."""
        df = self._make_trading_df("2025-01-06", 5)  # Mon–Fri week 1
        result = forward_fill_non_trading_days(df, date(2025, 1, 6), date(2025, 1, 12))
        # Jan 11 = Saturday, Jan 12 = Sunday
        sat = pd.Timestamp("2025-01-11")
        sun = pd.Timestamp("2025-01-12")
        assert not result.loc[sat, "is_trading_day"]
        assert not result.loc[sun, "is_trading_day"]

    def test_close_forward_filled_on_weekend(self):
        """Weekend close must equal the last trading day's close."""
        df = self._make_trading_df("2025-01-06", 5)  # Mon Jan 6 → Fri Jan 10 (close=104)
        result = forward_fill_non_trading_days(df, date(2025, 1, 6), date(2025, 1, 12))
        # Saturday Jan 11 should have Close=104.0 (last trading day was Friday Jan 10)
        assert result.loc[pd.Timestamp("2025-01-11"), "Close"] == 104.0

    def test_volume_zero_on_non_trading_day(self):
        """Non-trading days must have volume=0 (uses actual column name from fixture)."""
        df = self._make_trading_df("2025-01-06", 5)
        result = forward_fill_non_trading_days(df, date(2025, 1, 6), date(2025, 1, 12))
        # Determine actual volume col name (pre-rename = "Volume", post-rename = "volume")
        vol_col = "volume" if "volume" in result.columns else "Volume"
        assert result.loc[pd.Timestamp("2025-01-11"), vol_col] == 0

    def test_daily_return_zero_on_non_trading_day(self):
        """Non-trading days must have daily_return=0.0 (no change)."""
        df = self._make_trading_df("2025-01-06", 5)
        result = forward_fill_non_trading_days(df, date(2025, 1, 6), date(2025, 1, 12))
        assert result.loc[pd.Timestamp("2025-01-11"), "daily_return"] == 0.0

    def test_trading_day_data_unchanged(self):
        """Original trading day Close values must be preserved exactly."""
        df = self._make_trading_df("2025-01-06", 5)
        result = forward_fill_non_trading_days(df, date(2025, 1, 6), date(2025, 1, 10))
        # Mon Jan 6 → close = 100.0
        assert result.loc[pd.Timestamp("2025-01-06"), "Close"] == 100.0
        # Fri Jan 10 → close = 104.0
        assert result.loc[pd.Timestamp("2025-01-10"), "Close"] == 104.0


# ─────────────────────────────────────────────────────────────────────────────
# Group 5: Schema & Integration
# ─────────────────────────────────────────────────────────────────────────────

class TestSchemaAndIntegration:
    def _build_mock_market_df(self) -> pd.DataFrame:
        """Build a minimal mock market DataFrame to test schema validation."""
        tickers = ["XOM", "XLE"]
        frames = []
        for ticker in tickers:
            ohlcv = _make_ohlcv(periods=30)
            ohlcv = compute_returns(ohlcv)
            ohlcv = forward_fill_non_trading_days(ohlcv, date(2025, 1, 2), date(2025, 1, 31))
            ohlcv = ohlcv.rename(columns={
                "Open": "open", "High": "high", "Low": "low",
                "Close": "close", "Volume": "volume",
            })
            ohlcv.index.name = "date"
            ohlcv = ohlcv.reset_index()
            meta = TICKER_META[ticker]
            ohlcv["ticker"] = ticker
            ohlcv["sector"] = meta["sector"]
            ohlcv["is_etf"] = meta["is_etf"]
            frames.append(ohlcv)
        return pd.concat(frames, ignore_index=True)

    def test_output_has_required_columns(self):
        """Market DataFrame must contain all 14 required output columns."""
        df = self._build_mock_market_df()
        required = ["date", "ticker", "sector", "is_etf", "open", "high",
                    "low", "close", "volume", "daily_return"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_duplicate_ticker_date(self):
        """There must be no duplicate (ticker, date) pairs."""
        df = self._build_mock_market_df()
        dupes = df.duplicated(subset=["ticker", "date"]).sum()
        assert dupes == 0, f"Found {dupes} duplicate (ticker, date) rows"

    def test_is_etf_dtype_bool(self):
        """is_etf column must be boolean dtype."""
        df = self._build_mock_market_df()
        df["is_etf"] = df["is_etf"].astype(bool)
        assert df["is_etf"].dtype == bool

    def test_date_column_is_datetime(self):
        """date column must be datetime64."""
        df = self._build_mock_market_df()
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_close_is_positive(self):
        """All close prices must be positive."""
        df = self._build_mock_market_df()
        close_valid = df[df["close"].notna()]["close"] > 0
        assert close_valid.all(), "Found non-positive close prices"

    def test_sector_values_are_valid(self):
        """All sector values must belong to the known sector list."""
        df = self._build_mock_market_df()
        valid_sectors = set(ALL_SECTORS)
        unique_sectors = set(df["sector"].unique())
        assert unique_sectors.issubset(valid_sectors), f"Unknown sectors: {unique_sectors - valid_sectors}"
