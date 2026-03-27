"""
GEOSTOCKS — Market Data Pipeline
Session 2: Download OHLCV price data for 55 tickers (5 ETFs + 50 stocks)
using yfinance (free, no API key required). Computes returns, volatility,
and sector-level aggregates. Saves to data/processed/market.parquet.

Usage:
    python -m pipelines.market_pipeline

Resume:
    Simply re-run — the function is idempotent (force=False skips re-download).
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Optional  # noqa: F401 — kept for future type hints

import pandas as pd
import yfinance as yf
from loguru import logger

from config.settings import (
    ALL_SECTORS,
    ALL_TICKERS,
    MARKET_PARQUET,
    SECTOR_ETFS,
    SECTOR_STOCKS,
    START_DATE,
    END_DATE,
)
from utils.io_utils import load_parquet, parquet_exists, save_parquet
from utils.logging_utils import setup_logging

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Columns we expect from yfinance per ticker
_YF_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Output schema column order
_OUTPUT_COLUMNS = [
    "date",
    "ticker",
    "sector",
    "is_etf",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "daily_return",
    "return_3d",
    "return_7d",
    "volatility_20d",
    "volume_ratio",
]

# Batch size for yfinance downloads (avoids rate-limiting on large universes)
_BATCH_SIZE = 10
_BATCH_DELAY_SECONDS = 1.5


# ─────────────────────────────────────────────────────────────────────────────
# Ticker → Sector Mapping
# ─────────────────────────────────────────────────────────────────────────────

def _build_ticker_meta() -> dict[str, dict]:
    """
    Returns a dict mapping ticker → {sector, is_etf}.
    ETF tickers are mapped to their sector; stock tickers are mapped to their sector.
    """
    meta: dict[str, dict] = {}

    # ETFs
    for sector, etf in SECTOR_ETFS.items():
        meta[etf] = {"sector": sector, "is_etf": True}

    # Stocks
    for sector, stocks in SECTOR_STOCKS.items():
        for ticker in stocks:
            meta[ticker] = {"sector": sector, "is_etf": False}

    return meta


TICKER_META: dict[str, dict] = _build_ticker_meta()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Fetch Prices via yfinance
# ─────────────────────────────────────────────────────────────────────────────

def fetch_prices_yfinance(
    tickers: list[str],
    start_date: date,
    end_date: date,
) -> dict[str, pd.DataFrame]:
    """
    Download OHLCV data for a list of tickers using yfinance.
    Downloads in batches to avoid rate limiting.

    Returns:
        dict[ticker → DataFrame with columns [Open, High, Low, Close, Volume]]
        Only trading days are included; rows with all-NaN Close are dropped.
    """
    logger.info(f"Fetching {len(tickers)} tickers from {start_date} → {end_date}")
    results: dict[str, pd.DataFrame] = {}

    # Split into batches
    batches = [tickers[i : i + _BATCH_SIZE] for i in range(0, len(tickers), _BATCH_SIZE)]
    logger.info(f"Downloading in {len(batches)} batches of up to {_BATCH_SIZE}")

    for batch_num, batch in enumerate(batches, 1):
        logger.info(f"  Batch {batch_num}/{len(batches)}: {batch}")
        try:
            raw = yf.download(
                tickers=batch,
                start=start_date.isoformat(),
                # yfinance end is exclusive — add 1 day to include end_date
                end=pd.Timestamp(end_date) + pd.Timedelta(days=1),
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as exc:
            logger.error(f"  Batch {batch_num} download failed: {exc}")
            continue

        # Parse the multi-level column structure
        # yfinance 1.2.0 uses (Price, Ticker) MultiIndex; older versions use (Ticker, OHLCV)
        # Normalise to a flat {ticker: DataFrame} mapping regardless of version
        if len(batch) == 1:
            # Single ticker — always returns flat columns
            ticker = batch[0]
            df = raw.copy()
            # Strip any residual MultiIndex on columns
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(-1)
            df.index = pd.to_datetime(df.index)
            df = df.dropna(subset=["Close"])
            if not df.empty:
                results[ticker] = df[_YF_COLUMNS].copy()
                logger.info(f"    {ticker}: {len(df)} rows")
            else:
                logger.warning(f"    {ticker}: 0 rows (all NaN)")
        else:
            # Multi-ticker download — detect column level layout
            if isinstance(raw.columns, pd.MultiIndex):
                levels = raw.columns.names  # e.g. ['Price', 'Ticker'] or ['Ticker', 'Price']
                # Find which level contains OHLCV field names
                price_level = next(
                    (i for i, name in enumerate(levels)
                     if "Close" in raw.columns.get_level_values(i)),
                    0
                )
                ticker_level = 1 - price_level if len(levels) == 2 else None
            else:
                price_level = None
                ticker_level = None

            for ticker in batch:
                try:
                    if price_level is not None and ticker_level is not None:
                        # Select this ticker across all OHLCV columns
                        df = raw.xs(ticker, axis=1, level=ticker_level)
                    elif ticker in raw.columns.get_level_values(0):
                        df = raw[ticker].copy()
                    else:
                        logger.warning(f"    {ticker}: not found in downloaded columns")
                        continue

                    df.index = pd.to_datetime(df.index)
                    df = df.dropna(subset=["Close"])
                    if not df.empty:
                        results[ticker] = df[_YF_COLUMNS].copy()
                        logger.info(f"    {ticker}: {len(df)} rows")
                    else:
                        logger.warning(f"    {ticker}: 0 rows (all NaN)")
                except Exception as e:
                    logger.warning(f"    {ticker}: parse error — {e}")

        # Rate-limit guard
        if batch_num < len(batches):
            time.sleep(_BATCH_DELAY_SECONDS)

    logger.info(f"Successfully fetched {len(results)}/{len(tickers)} tickers")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 2. Compute Returns & Derived Features
# ─────────────────────────────────────────────────────────────────────────────

def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a per-ticker OHLCV DataFrame (sorted by date, Close column present),
    compute and append:
        daily_return    pct_change(1)  — single-day return
        return_3d       pct_change(3)  — 3-day forward-looking return
        return_7d       pct_change(7)  — 7-day forward-looking return
        volatility_20d  rolling(20).std() of daily_return  — realised vol
        volume_ratio    volume / rolling(20).mean(volume)   — volume surge indicator

    All NaNs at the start of the series are kept — they are forward-filled later
    for the GDELT join.
    """
    df = df.sort_index()
    close = df["Close"]
    volume = df["Volume"]

    df["daily_return"] = close.pct_change(1)
    df["return_3d"] = close.pct_change(3)
    df["return_7d"] = close.pct_change(7)
    df["volatility_20d"] = df["daily_return"].rolling(window=20, min_periods=10).std()
    df["volume_ratio"] = volume / volume.rolling(window=20, min_periods=10).mean()

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Compute Sector-Level Returns
# ─────────────────────────────────────────────────────────────────────────────

def compute_sector_returns(
    price_data: dict[str, pd.DataFrame],
    ticker_meta: dict[str, dict],
) -> dict[str, pd.Series]:
    """
    Compute equal-weighted average daily_return per sector (stocks only, no ETFs).

    Returns:
        dict[sector → pd.Series(index=date, values=avg_daily_return)]
    """
    sector_series: dict[str, list[pd.Series]] = {s: [] for s in ALL_SECTORS}

    for ticker, df in price_data.items():
        meta = ticker_meta.get(ticker, {})
        if meta.get("is_etf"):
            continue  # ETFs are excluded from sector aggregation
        sector = meta.get("sector")
        if sector and "daily_return" in df.columns:
            sector_series[sector].append(df["daily_return"].rename(ticker))

    result: dict[str, pd.Series] = {}
    for sector, series_list in sector_series.items():
        if series_list:
            combined = pd.concat(series_list, axis=1)
            result[sector] = combined.mean(axis=1, skipna=True).rename(f"{sector}_avg_return")
            logger.info(f"  Sector '{sector}': {len(series_list)} stocks, {len(result[sector])} dates")
        else:
            logger.warning(f"  Sector '{sector}': no stock data available")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. Forward-Fill Non-Trading Days
# ─────────────────────────────────────────────────────────────────────────────

def forward_fill_non_trading_days(df: pd.DataFrame, start_date: date, end_date: date) -> pd.DataFrame:
    """
    GDELT data is published every 15 minutes, 7 days a week.
    Market data only exists on trading days (Mon–Fri, no US holidays).
    This function:
        1. Reindexes the DataFrame to the full calendar date range.
        2. Forward-fills price/return values so every calendar day has a value.
        3. Adds a boolean column `is_trading_day` (True = original row, False = filled).

    This allows a left-join of GDELT events to market data on any calendar date.
    Handles both pre-rename ("Volume") and post-rename ("volume") column names.
    """
    full_index = pd.date_range(start=start_date, end=end_date, freq="D", name="date")
    original_dates = set(df.index.normalize())

    df = df.reindex(full_index)
    df["is_trading_day"] = df.index.isin(original_dates)

    # Determine actual volume column name (yfinance uses "Volume" before rename)
    vol_col = "volume" if "volume" in df.columns else "Volume" if "Volume" in df.columns else None

    # Forward-fill all columns except volume and is_trading_day
    skip = {"is_trading_day"}
    if vol_col:
        skip.add(vol_col)
    ffill_cols = [c for c in df.columns if c not in skip]
    df[ffill_cols] = df[ffill_cols].ffill()

    # Non-trading days have 0 volume and 0 daily_return (no change on non-trading days)
    if vol_col:
        df[vol_col] = df[vol_col].fillna(0).astype("int64")
    # Overwrite daily_return on non-trading days with 0 (forward-fill would carry last trade's return)
    if "daily_return" in df.columns:
        df.loc[~df["is_trading_day"], "daily_return"] = 0.0
        df["daily_return"] = df["daily_return"].fillna(0.0)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Build Market Table (Main Orchestrator)
# ─────────────────────────────────────────────────────────────────────────────

def build_market_table(
    tickers: list[str] = ALL_TICKERS,
    start_date: date = START_DATE,
    end_date: date = END_DATE,
    output_path: Path = MARKET_PARQUET,
    force: bool = False,
    ffill: bool = True,
) -> pd.DataFrame:
    """
    Full orchestrator with incremental/retry support:
        - If market.parquet already exists and force=False, checks which tickers
          are MISSING and only downloads those. Already-downloaded tickers are
          preserved. This makes re-runs after partial network failures safe.
        - If force=True, re-downloads all tickers from scratch.

    Output schema (market.parquet):
        date | ticker | sector | is_etf | open | high | low | close | volume
        | daily_return | return_3d | return_7d | volatility_20d | volume_ratio
        | is_trading_day
    """
    # ── Incremental mode: figure out which tickers still need downloading ──
    existing_df: pd.DataFrame | None = None
    tickers_to_fetch = list(tickers)

    if not force and parquet_exists(output_path):
        existing_df = load_parquet(output_path)
        existing_df["date"] = pd.to_datetime(existing_df["date"])
        already_have = set(existing_df["ticker"].unique())
        tickers_to_fetch = [t for t in tickers if t not in already_have]

        if not tickers_to_fetch:
            logger.info(
                f"market.parquet already has all {len(tickers)} tickers — skipping. "
                f"Use force=True to re-download everything."
            )
            return existing_df

        logger.info(
            f"market.parquet exists with {len(already_have)} tickers. "
            f"Fetching {len(tickers_to_fetch)} missing tickers: {tickers_to_fetch}"
        )

    logger.info("=" * 60)
    logger.info("GEOSTOCKS — Market Data Pipeline")
    logger.info(f"  Fetching   : {len(tickers_to_fetch)} tickers")
    logger.info(f"  Date range : {start_date} → {end_date}")
    logger.info(f"  Output     : {output_path}")
    logger.info("=" * 60)

    # Step 1: Download raw prices for missing tickers
    price_data = fetch_prices_yfinance(tickers_to_fetch, start_date, end_date)

    if not price_data:
        if existing_df is not None:
            logger.warning("No new tickers downloaded (all failed). Returning existing data.")
            return existing_df
        logger.error("No price data downloaded — aborting")
        raise RuntimeError("fetch_prices_yfinance returned empty dict")

    # Step 2: Compute per-ticker returns
    logger.info("Computing returns and derived features …")
    for ticker, df in price_data.items():
        price_data[ticker] = compute_returns(df)

    # Step 3: Build per-ticker rows for newly downloaded tickers
    logger.info("Building unified DataFrame …")
    frames: list[pd.DataFrame] = []

    for ticker, df in price_data.items():
        meta = TICKER_META.get(ticker, {"sector": "unknown", "is_etf": False})

        if ffill:
            df = forward_fill_non_trading_days(df, start_date, end_date)

        # Rename to lowercase output schema
        df = df.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        })

        df.index.name = "date"
        df = df.reset_index()

        # Attach metadata
        df["ticker"] = ticker
        df["sector"] = meta["sector"]
        df["is_etf"] = meta["is_etf"]

        frames.append(df)

    if not frames:
        if existing_df is not None:
            logger.warning("No new ticker frames built. Returning existing data.")
            return existing_df
        raise RuntimeError("No ticker frames built — check yfinance connection")

    new_df = pd.concat(frames, ignore_index=True)

    # Step 5: Merge with existing data (if any)
    if existing_df is not None:
        logger.info(f"Merging {len(new_df):,} new rows with {len(existing_df):,} existing rows …")
        market_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        market_df = new_df

    # Step 5b: Log sector coverage across the full merged dataset
    logger.info("Computing sector-level average returns (full dataset) …")
    full_price_data: dict[str, pd.DataFrame] = {}
    for tkr, grp in market_df[market_df["is_trading_day"].fillna(True)].groupby("ticker"):
        col_map = {"close": "Close", "daily_return": "daily_return"}
        full_price_data[tkr] = grp.set_index("date").rename(columns=col_map)
    sector_returns = compute_sector_returns(full_price_data, TICKER_META)
    for sector, series in sector_returns.items():
        non_null = series.notna().sum()
        logger.info(f"  {sector}: {non_null} trading days with return data")

    # Step 6: Column selection and ordering
    available_cols = [c for c in _OUTPUT_COLUMNS if c in market_df.columns]
    extra_cols = [c for c in market_df.columns if c not in _OUTPUT_COLUMNS]
    market_df = market_df[available_cols + extra_cols]

    # Step 7: Type casting
    market_df["date"] = pd.to_datetime(market_df["date"])
    market_df["is_etf"] = market_df["is_etf"].astype(bool)
    market_df["volume"] = market_df["volume"].fillna(0).astype("int64")

    float_cols = ["open", "high", "low", "close", "daily_return", "return_3d",
                  "return_7d", "volatility_20d", "volume_ratio"]
    for col in float_cols:
        if col in market_df.columns:
            market_df[col] = market_df[col].astype("float64")

    # Step 8: Deduplicate and sort
    before = len(market_df)
    market_df = market_df.drop_duplicates(subset=["ticker", "date"])
    after = len(market_df)
    if before != after:
        logger.warning(f"Dropped {before - after} duplicate (ticker, date) rows")

    market_df = market_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Step 9: Save
    save_parquet(market_df, output_path)

    logger.info("=" * 60)
    logger.info("✓ market.parquet saved")
    logger.info(f"  Rows        : {len(market_df):,}")
    logger.info(f"  Tickers     : {market_df['ticker'].nunique()}")
    logger.info(f"  Date range  : {market_df['date'].min().date()} → {market_df['date'].max().date()}")
    logger.info(f"  Trading days: {market_df[market_df.get('is_trading_day', pd.Series(True, index=market_df.index))]['date'].nunique()}")
    logger.info("=" * 60)

    return market_df


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    setup_logging(log_dir=Path("logs"), level="INFO")
    logger.info("Starting market pipeline …")

    df = build_market_table(
        tickers=ALL_TICKERS,
        start_date=START_DATE,
        end_date=END_DATE,
        output_path=MARKET_PARQUET,
        force=False,
        ffill=True,
    )

    print(f"\n{'=' * 50}")
    print("✓ Done! market.parquet summary:")
    print(f"  Shape   : {df.shape}")
    print(f"  Tickers : {df['ticker'].nunique()}")
    print(f"  Sectors : {df['sector'].unique().tolist()}")
    print(f"  Dates   : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"{'=' * 50}")
    print("\nSample (first 5 rows):")
    print(df.head().to_string())
