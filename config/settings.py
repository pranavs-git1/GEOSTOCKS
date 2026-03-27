"""
GEOSTOCKS — Central Configuration
All paths, dates, API URLs, sector/stock universe defined here.
Import from this module everywhere. Never hardcode values in pipeline scripts.
"""

from pathlib import Path
from datetime import date

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FINAL_DIR = DATA_DIR / "final"

GDELT_RAW_DIR = RAW_DIR / "gdelt"
NEWS_RAW_DIR = RAW_DIR / "news"
MARKET_RAW_DIR = RAW_DIR / "market"
MACRO_RAW_DIR = RAW_DIR / "macro"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "models"

# Create directories if they don't exist
for _dir in [
    GDELT_RAW_DIR, NEWS_RAW_DIR, MARKET_RAW_DIR, MACRO_RAW_DIR,
    PROCESSED_DIR, FINAL_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Processed data paths
# ─────────────────────────────────────────────
EVENTS_PARQUET = PROCESSED_DIR / "events.parquet"
NEWS_PARQUET = PROCESSED_DIR / "news.parquet"
MARKET_PARQUET = PROCESSED_DIR / "market.parquet"
MACRO_PARQUET = PROCESSED_DIR / "macro.parquet"
AGGREGATED_PARQUET = PROCESSED_DIR / "aggregated.parquet"
TRAINING_DATASET_PARQUET = FINAL_DIR / "training_dataset.parquet"

# ─────────────────────────────────────────────
# Date Ranges
# ─────────────────────────────────────────────

# Development range — 15 months, used to build and test the initial model
DEV_START_DATE = date(2025, 1, 1)
DEV_END_DATE = date(2026, 3, 12)

# Full historical range — 10 years, used for production
FULL_START_DATE = date(2016, 1, 1)
FULL_END_DATE = date(2026, 3, 12)

# Active range — switch to FULL_START_DATE / FULL_END_DATE when ready
START_DATE = DEV_START_DATE
END_DATE = DEV_END_DATE

# ML temporal split boundaries
TRAIN_END_DATE = date(2025, 9, 30)    # ~9 months training
VAL_END_DATE = date(2025, 12, 31)     # ~3 months validation
# Test: 2026-01-01 → 2026-03-12 (~2.5 months)

# ─────────────────────────────────────────────
# GDELT URLs
# ─────────────────────────────────────────────
GDELT_BASE_URL = "http://data.gdeltproject.org/gdeltv2/"
GDELT_MASTER_LIST_URL = "http://data.gdeltproject.org/gdeltv2/masterfilelist.txt"
GDELT_MASTER_LAST_UPDATE_URL = "http://data.gdeltproject.org/gdeltv2/lastupdate.txt"

# ─────────────────────────────────────────────
# Sector & Stock Universe
# ─────────────────────────────────────────────
SECTOR_ETFS: dict[str, str] = {
    "energy": "XLE",
    "defense": "ITA",
    "airlines": "JETS",
    "semiconductors": "SOXX",
    "banking": "KBE",
}

SECTOR_STOCKS: dict[str, list[str]] = {
    "energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "VLO", "PSX", "OXY", "HAL"],
    "defense": ["LMT", "RTX", "NOC", "GD", "BA", "LHX", "HII", "TXT", "LDOS", "KTOS"],
    # SAVE (Spirit), HA (Hawaiian), MESA confirmed delisted — removed 2026-03-14
    "airlines": ["DAL", "UAL", "LUV", "AAL", "ALK", "JBLU", "SKYW"],
    "semiconductors": ["NVDA", "AMD", "INTC", "TSM", "AVGO", "QCOM", "TXN", "MU", "AMAT", "LRCX"],
    "banking": ["JPM", "BAC", "WFC", "GS", "MS", "C", "USB", "PNC", "TFC", "SCHW"],
}

ALL_SECTORS: list[str] = list(SECTOR_ETFS.keys())
ALL_ETFS: list[str] = list(SECTOR_ETFS.values())
ALL_STOCKS: list[str] = [s for stocks in SECTOR_STOCKS.values() for s in stocks]
ALL_TICKERS: list[str] = ALL_ETFS + ALL_STOCKS  # 52 total (3 delisted airlines removed)

# ─────────────────────────────────────────────
# FRED Series IDs
# ─────────────────────────────────────────────
FRED_SERIES: dict[str, str] = {
    "oil_price": "DCOILWTICO",       # WTI Crude Oil (daily)
    "oil_brent": "DCOILBRENTEU",     # Brent Crude Oil (daily) — replaces unavailable gold series
    "vix": "VIXCLS",                  # VIX Volatility Index (daily)
    "fed_funds_rate": "DFF",          # Federal Funds Rate (daily)
    "treasury_10y": "DGS10",          # 10-Year Treasury Yield (daily)
    "treasury_2y": "DGS2",            # 2-Year Treasury Yield (daily)
    "usd_index": "DTWEXBGS",          # Trade-Weighted USD Index (daily)
    "cpi": "CPIAUCSL",                # CPI (monthly — forward-filled to daily)
    "unemployment": "UNRATE",         # Unemployment Rate (monthly)
    "sp500": "SP500",                 # S&P 500 Index (daily)
}

# ─────────────────────────────────────────────
# News Query Config
# ─────────────────────────────────────────────
GEOPOLITICAL_QUERIES: list[str] = [
    "sanctions", "military conflict", "trade war", "tariffs",
    "oil prices", "OPEC", "nuclear", "missile", "invasion",
    "ceasefire", "peace talks", "supply chain", "semiconductor shortage",
    "interest rate", "federal reserve", "inflation", "recession",
    "NATO", "defense spending", "cybersecurity attack",
    "Middle East conflict", "China Taiwan", "Russia Ukraine",
]

# ─────────────────────────────────────────────
# ML Config
# ─────────────────────────────────────────────
RANDOM_SEED = 42
TARGET_COLUMNS: list[str] = [
    "sector_return_3d",
    "sector_return_7d",
    "sector_direction_3d",
    "sector_direction_7d",
]

# ─────────────────────────────────────────────
# HTTP Config
# ─────────────────────────────────────────────
HTTP_TIMEOUT = 30        # seconds
HTTP_MAX_RETRIES = 3
HTTP_RETRY_BACKOFF = 2   # exponential base (seconds)
