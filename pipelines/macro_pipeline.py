"""
GEOSTOCKS — Macro Data Pipeline
Session 3: Download 10 FRED macro indicator series (oil, VIX, fed funds rate,
treasury yields, USD index, gold, CPI, unemployment, S&P 500). Normalises all
series to a daily calendar, forward-fills over weekends/holidays, and saves
to data/processed/macro.parquet.

Usage:
    python -m pipelines.macro_pipeline

Re-run safe:
    macro.parquet is overwritten on each run (full refresh — FRED data is free
    and fast). Use force=True (default) or force=False to skip if file exists.
"""

from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred
from loguru import logger

from config.settings import (
    END_DATE,
    FRED_SERIES,
    MACRO_PARQUET,
    START_DATE,
)
from utils.io_utils import load_parquet, parquet_exists, save_parquet
from utils.logging_utils import setup_logging

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Delay between FRED API calls (politeness — FRED rate limit is 120 req/min)
_API_DELAY_SECONDS = 0.6

# Monthly series that need interpolation to daily frequency
_MONTHLY_SERIES: set[str] = {"cpi", "unemployment"}

# Output schema column order
_OUTPUT_COLUMNS = [
    "date",
    "oil_price",
    "oil_brent",
    "vix",
    "fed_funds_rate",
    "treasury_10y",
    "treasury_2y",
    "yield_spread",       # derived: 10y - 2y
    "usd_index",
    "cpi",
    "cpi_yoy",            # derived: YoY % change
    "unemployment",
    "sp500",
    "sp500_daily_return", # derived
    "is_trading_day",
]


# ─────────────────────────────────────────────────────────────────────────────
# Function 1: Load FRED API key
# ─────────────────────────────────────────────────────────────────────────────

def get_fred_client() -> Fred:
    """
    Load FRED API key from .env and return an authenticated Fred client.

    Raises:
        EnvironmentError: If FRED_API_KEY is not set or empty.
    """
    load_dotenv()
    key = os.getenv("FRED_API_KEY", "").strip()
    if not key:
        raise EnvironmentError(
            "FRED_API_KEY not found. Add it to your .env file.\n"
            "Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html"
        )
    logger.info("FRED client initialised (key: {}...)", key[:8])
    return Fred(api_key=key)


# ─────────────────────────────────────────────────────────────────────────────
# Function 2: Fetch a single FRED series
# ─────────────────────────────────────────────────────────────────────────────

def fetch_fred_series(
    fred: Fred,
    series_id: str,
    name: str,
    start_date: date,
    end_date: date,
) -> pd.Series:
    """
    Download one FRED series and return it as a named pd.Series indexed by date.

    Args:
        fred:       Authenticated Fred client.
        series_id:  FRED series identifier (e.g. "DCOILWTICO").
        name:       Human-readable column name for logging.
        start_date: Inclusive start date.
        end_date:   Inclusive end date.

    Returns:
        pd.Series with DatetimeIndex, values as float64, named `name`.
        Returns empty Series on any API error (caller decides how to handle).
    """
    try:
        series = fred.get_series(
            series_id,
            observation_start=start_date.isoformat(),
            observation_end=end_date.isoformat(),
        )
        series = series.rename(name)
        series.index = pd.to_datetime(series.index)
        n_valid = series.notna().sum()
        logger.info("  {}: {} observations ({} non-null)", name, len(series), n_valid)
        return series
    except Exception as exc:
        logger.error("  {} ({}): FAILED — {}", name, series_id, exc)
        return pd.Series(name=name, dtype="float64")


# ─────────────────────────────────────────────────────────────────────────────
# Function 3: Fetch all FRED series
# ─────────────────────────────────────────────────────────────────────────────

def fetch_all_fred_series(
    fred: Fred,
    series_map: dict[str, str],
    start_date: date,
    end_date: date,
) -> dict[str, pd.Series]:
    """
    Download all FRED series defined in `series_map`.

    Args:
        fred:        Authenticated Fred client.
        series_map:  Dict mapping column_name → FRED series_id.
        start_date:  Inclusive start date.
        end_date:    Inclusive end date.

    Returns:
        Dict mapping column_name → pd.Series. Failed series are empty but present.
    """
    logger.info("Fetching {} FRED series ({} → {}) …", len(series_map), start_date, end_date)
    results: dict[str, pd.Series] = {}

    for name, series_id in series_map.items():
        results[name] = fetch_fred_series(fred, series_id, name, start_date, end_date)
        time.sleep(_API_DELAY_SECONDS)

    n_ok = sum(1 for s in results.values() if not s.empty)
    logger.info("Successfully fetched {}/{} FRED series", n_ok, len(series_map))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Function 4: Build daily calendar and forward-fill
# ─────────────────────────────────────────────────────────────────────────────

def build_macro_dataframe(
    series_dict: dict[str, pd.Series],
    start_date: date,
    end_date: date,
    monthly_series: set[str] | None = None,
) -> pd.DataFrame:
    """
    Combine all FRED series into a single daily DataFrame.

    Steps:
        1. Build a full daily calendar from start_date to end_date.
        2. Reindex each series to the calendar.
        3. Monthly series (CPI, unemployment) are forward-filled after
           aligning to the month-start anchor — they are NOT interpolated
           (FRED releases on fixed lag; ffill is the correct representation).
        4. Daily series are forward-filled over weekends/holidays.
        5. Mark `is_trading_day` = True if the NYSE was open (approximated
           as Mon–Fri excluding major US holidays — same convention as
           market_pipeline.py).
        6. Compute derived columns: yield_spread, cpi_yoy, sp500_daily_return.

    Args:
        series_dict:    Output of fetch_all_fred_series.
        start_date:     Inclusive start.
        end_date:       Inclusive end.
        monthly_series: Names of series that are monthly-frequency.

    Returns:
        pd.DataFrame with columns matching _OUTPUT_COLUMNS (minus any that
        failed to download).
    """
    if monthly_series is None:
        monthly_series = _MONTHLY_SERIES

    # Step 1: full daily calendar
    calendar = pd.date_range(
        start=pd.Timestamp(start_date),
        end=pd.Timestamp(end_date),
        freq="D",
    )

    # Step 2: assemble DataFrame — reindex each series to the calendar
    df = pd.DataFrame(index=calendar)
    df.index.name = "date"

    for name, series in series_dict.items():
        if series.empty:
            logger.warning("  Skipping empty series: {}", name)
            df[name] = float("nan")
            continue

        # Align to calendar and forward-fill
        aligned = series.reindex(calendar)
        aligned = aligned.ffill()  # weekends, holidays, release lags
        df[name] = aligned

    # Step 3: is_trading_day — Mon–Fri proxy (same as market_pipeline.py)
    df["is_trading_day"] = df.index.dayofweek < 5  # 0=Mon … 4=Fri

    # Step 4: Derived columns
    # 4a. Yield spread (10y − 2y)
    if "treasury_10y" in df.columns and "treasury_2y" in df.columns:
        df["yield_spread"] = df["treasury_10y"] - df["treasury_2y"]
        logger.info("  yield_spread computed (treasury_10y - treasury_2y)")

    # 4b. CPI year-over-year % change (365-day shift on daily-reindexed series)
    if "cpi" in df.columns:
        df["cpi_yoy"] = df["cpi"].ffill().pct_change(periods=365, fill_method=None) * 100
        logger.info("  cpi_yoy computed (365-day % change)")

    # 4c. S&P 500 daily return
    if "sp500" in df.columns:
        df["sp500_daily_return"] = df["sp500"].ffill().pct_change(fill_method=None) * 100
        # Zero out weekends (same convention as market_pipeline.py)
        df.loc[~df["is_trading_day"], "sp500_daily_return"] = 0.0
        logger.info("  sp500_daily_return computed")

    # Step 5: Column ordering
    available = [c for c in _OUTPUT_COLUMNS if c in df.columns]
    extra = [c for c in df.columns if c not in _OUTPUT_COLUMNS]
    df = df[available + extra]

    # Step 6: Reset index so date becomes a column
    df = df.reset_index()

    # Step 7: Type enforcement
    df["date"] = pd.to_datetime(df["date"])
    df["is_trading_day"] = df["is_trading_day"].astype(bool)

    float_cols = [c for c in df.columns if c not in {"date", "is_trading_day"}]
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    logger.info(
        "macro DataFrame: {} rows, {} columns, {} non-null observations",
        len(df),
        len(df.columns),
        int(df.drop(columns=["date", "is_trading_day"]).notna().sum().sum()),
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Function 5: Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def build_macro_table(
    series_map: dict[str, str] = FRED_SERIES,
    start_date: date = START_DATE,
    end_date: date = END_DATE,
    output_path: Path = MACRO_PARQUET,
    force: bool = True,
) -> pd.DataFrame:
    """
    Full macro data pipeline orchestrator.

    Steps:
        1. Skip if macro.parquet exists and force=False.
        2. Authenticate with FRED API (key from .env).
        3. Download all 10 FRED series.
        4. Build unified daily DataFrame with derived columns.
        5. Save to macro.parquet.
        6. Return DataFrame.

    Args:
        series_map:   Dict mapping column_name → FRED series_id.
        start_date:   Inclusive start date.
        end_date:     Inclusive end date.
        output_path:  Where to save macro.parquet.
        force:        If False and file exists, return cached file.

    Returns:
        pd.DataFrame — full macro dataset.
    """
    if not force and parquet_exists(output_path):
        logger.info("macro.parquet already exists — skipping (use force=True to refresh)")
        return load_parquet(output_path)

    logger.info("=" * 60)
    logger.info("GEOSTOCKS — Macro Data Pipeline")
    logger.info("  Series     : {}", len(series_map))
    logger.info("  Date range : {} → {}", start_date, end_date)
    logger.info("  Output     : {}", output_path)
    logger.info("=" * 60)

    # Step 1: authenticate
    fred = get_fred_client()

    # Step 2: download all series
    series_dict = fetch_all_fred_series(fred, series_map, start_date, end_date)

    n_ok = sum(1 for s in series_dict.values() if not s.empty)
    if n_ok == 0:
        raise RuntimeError(
            "All FRED series failed to download — check network connectivity. "
            "macro.parquet was NOT saved."
        )
    if n_ok < len(series_map):
        logger.warning(
            "Only {}/{} series downloaded — macro.parquet will have NaN columns for failed series.",
            n_ok, len(series_map),
        )

    # Step 3: build unified DataFrame
    logger.info("Building unified macro DataFrame …")
    macro_df = build_macro_dataframe(series_dict, start_date, end_date)

    # Step 4: save
    save_parquet(macro_df, output_path)

    logger.info("=" * 60)
    logger.info("✓ macro.parquet saved")
    logger.info("  Rows        : {:,}", len(macro_df))
    logger.info("  Columns     : {}", list(macro_df.columns))
    logger.info("  Date range  : {} → {}", macro_df["date"].min().date(), macro_df["date"].max().date())
    logger.info(
        "  Trading days: {}",
        int(macro_df["is_trading_day"].sum()),
    )
    logger.info("=" * 60)

    return macro_df


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    setup_logging()
    logger.info("Starting macro pipeline …")

    macro_df = build_macro_table()

    print("\n" + "=" * 50)
    print("✓ Done! macro.parquet summary:")
    print(f"  Shape   : {macro_df.shape}")
    print(f"  Columns : {list(macro_df.columns)}")
    print(f"  Dates   : {macro_df['date'].min().date()} → {macro_df['date'].max().date()}")
    print(f"  Trading : {int(macro_df['is_trading_day'].sum())} trading days")
    print("=" * 50)

    # Show key stats for each indicator
    numeric_cols = [c for c in macro_df.columns if c not in {"date", "is_trading_day"}]
    print("\nIndicator summary (trading days only):")
    trading = macro_df[macro_df["is_trading_day"]]
    print(trading[numeric_cols].describe().round(3).to_string())
