"""
GEOSTOCKS — Unit Tests: Macro Pipeline
Session 3: 30 tests across 5 test classes.

All tests use synthetic data — no network or FRED API key required.
Run with: pytest tests/test_macro_pipeline.py -v
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
from pipelines.macro_pipeline import (
    _MONTHLY_SERIES,
    _OUTPUT_COLUMNS,
    build_macro_dataframe,
    fetch_fred_series,
    fetch_all_fred_series,
    build_macro_table,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

START = date(2025, 1, 1)
END = date(2025, 3, 31)


def _make_daily_series(name: str, start=START, end=END, value: float = 100.0) -> pd.Series:
    """Create a synthetic daily pd.Series indexed by DatetimeIndex."""
    idx = pd.date_range(start=start, end=end, freq="D")
    return pd.Series(value, index=idx, name=name, dtype="float64")


def _make_monthly_series(name: str, start=START, end=END, value: float = 310.0) -> pd.Series:
    """Create a synthetic monthly pd.Series (first of each month)."""
    idx = pd.date_range(start=start, end=end, freq="MS")
    return pd.Series(value, index=idx, name=name, dtype="float64")


def _make_full_series_dict(start=START, end=END) -> dict[str, pd.Series]:
    """Create a synthetic series_dict matching all 10 FRED_SERIES names."""
    return {
        "oil_price": _make_daily_series("oil_price", start, end, 75.0),
        "oil_brent": _make_daily_series("oil_brent", start, end, 78.0),
        "vix": _make_daily_series("vix", start, end, 18.5),
        "fed_funds_rate": _make_daily_series("fed_funds_rate", start, end, 4.33),
        "treasury_10y": _make_daily_series("treasury_10y", start, end, 4.5),
        "treasury_2y": _make_daily_series("treasury_2y", start, end, 4.2),
        "usd_index": _make_daily_series("usd_index", start, end, 104.0),
        "cpi": _make_monthly_series("cpi", start, end, 315.0),
        "unemployment": _make_monthly_series("unemployment", start, end, 4.1),
        "sp500": _make_daily_series("sp500", start, end, 5800.0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Class 1: TestFredSeriesConstants (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestFredSeriesConstants:

    def test_monthly_series_set_contains_cpi(self):
        assert "cpi" in _MONTHLY_SERIES

    def test_monthly_series_set_contains_unemployment(self):
        assert "unemployment" in _MONTHLY_SERIES

    def test_output_columns_starts_with_date(self):
        assert _OUTPUT_COLUMNS[0] == "date"

    def test_output_columns_contains_derived_columns(self):
        for col in ("yield_spread", "cpi_yoy", "sp500_daily_return", "is_trading_day"):
            assert col in _OUTPUT_COLUMNS, f"Missing derived column: {col}"

    def test_output_columns_contains_all_fred_names(self):
        from config.settings import FRED_SERIES
        for name in FRED_SERIES:
            assert name in _OUTPUT_COLUMNS, f"FRED series '{name}' not in _OUTPUT_COLUMNS"


# ─────────────────────────────────────────────────────────────────────────────
# Class 2: TestFetchFredSeries (6 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestFetchFredSeries:

    def _mock_fred(self, return_value: pd.Series) -> MagicMock:
        fred = MagicMock()
        fred.get_series.return_value = return_value
        return fred

    def test_returns_named_series(self):
        raw = pd.Series([75.0, 76.0], index=pd.date_range("2025-01-01", periods=2, freq="D"))
        fred = self._mock_fred(raw)
        result = fetch_fred_series(fred, "DCOILWTICO", "oil_price", START, END)
        assert result.name == "oil_price"

    def test_index_is_datetimeindex(self):
        raw = pd.Series([75.0], index=pd.date_range("2025-01-01", periods=1, freq="D"))
        fred = self._mock_fred(raw)
        result = fetch_fred_series(fred, "DCOILWTICO", "oil_price", START, END)
        assert isinstance(result.index, pd.DatetimeIndex)

    def test_returns_float_values(self):
        raw = pd.Series([75.5, 76.1], index=pd.date_range("2025-01-01", periods=2, freq="D"))
        fred = self._mock_fred(raw)
        result = fetch_fred_series(fred, "DCOILWTICO", "oil_price", START, END)
        assert result.dtype == "float64"

    def test_api_error_returns_empty_series(self):
        fred = MagicMock()
        fred.get_series.side_effect = Exception("API error")
        result = fetch_fred_series(fred, "BADID", "bad_series", START, END)
        assert result.empty
        assert result.name == "bad_series"

    def test_passes_date_range_to_api(self):
        raw = pd.Series([4.33], index=pd.date_range("2025-01-01", periods=1, freq="D"))
        fred = self._mock_fred(raw)
        fetch_fred_series(fred, "DFF", "fed_funds_rate", START, END)
        call_kwargs = fred.get_series.call_args
        assert "2025-01-01" in str(call_kwargs)
        assert "2025-03-31" in str(call_kwargs)

    def test_non_null_count_logged(self):
        """Series with some NaN values should still return successfully."""
        raw = pd.Series(
            [75.0, float("nan"), 76.0],
            index=pd.date_range("2025-01-01", periods=3, freq="D"),
        )
        fred = self._mock_fred(raw)
        result = fetch_fred_series(fred, "DCOILWTICO", "oil_price", START, END)
        assert result.notna().sum() == 2


# ─────────────────────────────────────────────────────────────────────────────
# Class 3: TestFetchAllFredSeries (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestFetchAllFredSeries:

    def _mock_fred_multi(self) -> MagicMock:
        """Mock Fred that returns a short series for any series_id."""
        fred = MagicMock()
        def _get(series_id, observation_start=None, observation_end=None):
            return pd.Series(
                [1.0, 2.0, 3.0],
                index=pd.date_range("2025-01-01", periods=3, freq="D"),
            )
        fred.get_series.side_effect = _get
        return fred

    def test_returns_dict_with_all_keys(self):
        fred = self._mock_fred_multi()
        series_map = {"oil_price": "DCOILWTICO", "vix": "VIXCLS"}
        result = fetch_all_fred_series(fred, series_map, START, END)
        assert set(result.keys()) == {"oil_price", "vix"}

    def test_all_values_are_series(self):
        fred = self._mock_fred_multi()
        series_map = {"oil_price": "DCOILWTICO", "vix": "VIXCLS"}
        result = fetch_all_fred_series(fred, series_map, START, END)
        for name, s in result.items():
            assert isinstance(s, pd.Series), f"{name} is not a Series"

    def test_failed_series_is_empty_not_missing(self):
        fred = MagicMock()
        fred.get_series.side_effect = Exception("timeout")
        series_map = {"oil_price": "DCOILWTICO"}
        result = fetch_all_fred_series(fred, series_map, START, END)
        assert "oil_price" in result
        assert result["oil_price"].empty

    def test_calls_api_once_per_series(self):
        fred = self._mock_fred_multi()
        series_map = {"a": "AA", "b": "BB", "c": "CC"}
        fetch_all_fred_series(fred, series_map, START, END)
        assert fred.get_series.call_count == 3

    def test_series_names_match_keys(self):
        fred = self._mock_fred_multi()
        series_map = {"oil_price": "DCOILWTICO", "fed_funds_rate": "DFF"}
        result = fetch_all_fred_series(fred, series_map, START, END)
        for name, s in result.items():
            assert s.name == name


# ─────────────────────────────────────────────────────────────────────────────
# Class 4: TestBuildMacroDataframe (9 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildMacroDataframe:

    def test_output_has_date_column(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        assert "date" in df.columns

    def test_row_count_equals_calendar_days(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        expected = (pd.Timestamp(END) - pd.Timestamp(START)).days + 1
        assert len(df) == expected

    def test_date_column_is_datetime(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_is_trading_day_column_exists(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        assert "is_trading_day" in df.columns

    def test_is_trading_day_false_on_weekends(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        df["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
        weekends = df[df["dow"] >= 5]
        assert (~weekends["is_trading_day"]).all()

    def test_yield_spread_computed(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        assert "yield_spread" in df.columns
        # treasury_10y=4.5, treasury_2y=4.2 → spread=0.3
        assert abs(df["yield_spread"].dropna().iloc[0] - 0.3) < 1e-6

    def test_sp500_daily_return_zero_on_weekends(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        assert "sp500_daily_return" in df.columns
        weekends = df[pd.to_datetime(df["date"]).dt.dayofweek >= 5]
        assert (weekends["sp500_daily_return"] == 0.0).all()

    def test_cpi_yoy_column_exists(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        assert "cpi_yoy" in df.columns

    def test_empty_series_becomes_nan_column(self):
        sd = _make_full_series_dict()
        sd["vix"] = pd.Series(name="vix", dtype="float64")  # empty
        df = build_macro_dataframe(sd, START, END)
        assert "vix" in df.columns
        assert df["vix"].isna().all()

    def test_monthly_series_forward_filled(self):
        """CPI is monthly — on daily reindex it should be ffilled, not NaN."""
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        # After ffill, most rows should have a non-null cpi value
        # (first days before first obs may be NaN, but most should be filled)
        non_null_pct = df["cpi"].notna().mean()
        assert non_null_pct > 0.9, f"Expected >90% non-null CPI, got {non_null_pct:.1%}"

    def test_no_duplicate_dates(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        assert df["date"].nunique() == len(df)

    def test_all_numeric_columns_are_float64(self):
        sd = _make_full_series_dict()
        df = build_macro_dataframe(sd, START, END)
        non_meta = [c for c in df.columns if c not in {"date", "is_trading_day"}]
        for col in non_meta:
            assert df[col].dtype == "float64", f"{col} dtype={df[col].dtype}"


# ─────────────────────────────────────────────────────────────────────────────
# Class 5: TestBuildMacroTable (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildMacroTable:

    def _mock_fred_client(self) -> MagicMock:
        fred = MagicMock()
        def _get(series_id, observation_start=None, observation_end=None):
            return pd.Series(
                [100.0] * 90,
                index=pd.date_range("2025-01-01", periods=90, freq="D"),
            )
        fred.get_series.side_effect = _get
        return fred

    @patch("pipelines.macro_pipeline.get_fred_client")
    @patch("pipelines.macro_pipeline.parquet_exists", return_value=False)
    @patch("pipelines.macro_pipeline.save_parquet")
    def test_returns_dataframe(self, mock_save, mock_exists, mock_get_fred):
        mock_get_fred.return_value = self._mock_fred_client()
        result = build_macro_table(start_date=START, end_date=END)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    @patch("pipelines.macro_pipeline.get_fred_client")
    @patch("pipelines.macro_pipeline.parquet_exists", return_value=False)
    @patch("pipelines.macro_pipeline.save_parquet")
    def test_calls_save_parquet(self, mock_save, mock_exists, mock_get_fred):
        mock_get_fred.return_value = self._mock_fred_client()
        build_macro_table(start_date=START, end_date=END)
        mock_save.assert_called_once()

    @patch("pipelines.macro_pipeline.parquet_exists", return_value=True)
    @patch("pipelines.macro_pipeline.load_parquet")
    def test_skips_download_when_force_false_and_file_exists(self, mock_load, mock_exists):
        mock_load.return_value = pd.DataFrame({"date": [pd.Timestamp("2025-01-01")]})
        result = build_macro_table(force=False, start_date=START, end_date=END)
        mock_load.assert_called_once()
        assert isinstance(result, pd.DataFrame)

    @patch("pipelines.macro_pipeline.get_fred_client")
    @patch("pipelines.macro_pipeline.parquet_exists", return_value=True)
    @patch("pipelines.macro_pipeline.save_parquet")
    def test_force_true_re_downloads_even_if_file_exists(self, mock_save, mock_exists, mock_get_fred):
        mock_get_fred.return_value = self._mock_fred_client()
        build_macro_table(force=True, start_date=START, end_date=END)
        mock_get_fred.assert_called_once()
        mock_save.assert_called_once()

    @patch("pipelines.macro_pipeline.get_fred_client")
    @patch("pipelines.macro_pipeline.parquet_exists", return_value=False)
    @patch("pipelines.macro_pipeline.save_parquet")
    def test_dataframe_has_required_columns(self, mock_save, mock_exists, mock_get_fred):
        mock_get_fred.return_value = self._mock_fred_client()
        result = build_macro_table(start_date=START, end_date=END)
        for col in ("date", "is_trading_day"):
            assert col in result.columns, f"Missing required column: {col}"
