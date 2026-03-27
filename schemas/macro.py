"""
GEOSTOCKS — Pydantic Schemas for Macroeconomic Indicators
"""

from datetime import date
from typing import Optional
from pydantic import BaseModel, Field


class MacroIndicators(BaseModel):
    """
    Daily macroeconomic indicator snapshot.
    All values are forward-filled from last available data.
    Monthly series (CPI, unemployment) are interpolated to daily.
    """
    date: date

    # Oil
    oil_price: Optional[float] = Field(None, gt=0, description="WTI Crude USD/barrel")
    oil_change_pct: Optional[float] = None
    oil_7d_change: Optional[float] = None

    # Volatility
    vix: Optional[float] = Field(None, ge=0, description="VIX index")
    vix_change: Optional[float] = None
    vix_ma_20d: Optional[float] = Field(None, ge=0)

    # Interest rates
    fed_funds_rate: Optional[float] = Field(None, ge=0)
    treasury_10y: Optional[float] = Field(None, ge=0)
    treasury_2y: Optional[float] = Field(None, ge=0)
    yield_spread: Optional[float] = None  # Can be negative (inverted yield curve)

    # Currency & commodities
    usd_index: Optional[float] = Field(None, gt=0)
    gold_price: Optional[float] = Field(None, gt=0)
    gold_change_pct: Optional[float] = None

    # Macro
    cpi: Optional[float] = Field(None, gt=0)
    unemployment: Optional[float] = Field(None, ge=0, le=100)
    sp500: Optional[float] = Field(None, gt=0)

    model_config = {"extra": "forbid"}
