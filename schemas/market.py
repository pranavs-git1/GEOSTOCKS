"""
GEOSTOCKS — Pydantic Schemas for Market Price Data
"""

from datetime import date
from typing import Optional, Literal
from pydantic import BaseModel, Field


SectorName = Literal["energy", "defense", "airlines", "semiconductors", "banking"]


class MarketPrice(BaseModel):
    """
    A single daily OHLCV record for a stock or ETF.
    """
    date: date
    ticker: str = Field(..., min_length=1, max_length=10)
    sector: SectorName
    is_etf: bool
    open: Optional[float] = Field(None, gt=0)
    high: Optional[float] = Field(None, gt=0)
    low: Optional[float] = Field(None, gt=0)
    close: Optional[float] = Field(None, gt=0)
    volume: Optional[int] = Field(None, ge=0)

    # Derived — computed after ingestion
    daily_return: Optional[float] = None
    return_3d: Optional[float] = None
    return_7d: Optional[float] = None
    volatility_20d: Optional[float] = Field(None, ge=0)
    volume_ratio: Optional[float] = Field(None, ge=0)

    model_config = {"extra": "forbid"}


class SectorFeatures(BaseModel):
    """
    Sector-level aggregated market features for a single date.
    Based on the sector's ETF prices.
    """
    date: date
    sector: SectorName

    # Returns (from ETF)
    sector_return_1d: Optional[float] = None
    sector_return_3d: Optional[float] = None
    sector_return_7d: Optional[float] = None
    sector_momentum_20d: Optional[float] = None

    # Risk metrics
    sector_volatility_20d: Optional[float] = Field(None, ge=0)
    sector_volume_ratio: Optional[float] = Field(None, ge=0)
    sector_rsi_14: Optional[float] = Field(None, ge=0, le=100)

    model_config = {"extra": "forbid"}
