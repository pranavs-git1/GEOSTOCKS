"""
GEOSTOCKS — Pydantic Schemas for Training Dataset
"""

from datetime import date
from typing import Optional, Literal
from pydantic import BaseModel, Field


SectorName = Literal["energy", "defense", "airlines", "semiconductors", "banking"]


class TrainingRow(BaseModel):
    """
    A single row in the final ML training dataset.
    One row per (date, sector) pair.

    LEAKAGE RULES (enforced by construction, not here):
    - All features use data from date t or earlier
    - All targets use data from t+1 onward
    - sector_return_*_lag* features are from t-1, t-2, etc.
    """
    # Identifiers
    date: date
    sector: SectorName

    # Event features (same for all sectors on a given date)
    military_events_count: int = Field(default=0, ge=0)
    sanctions_events_count: int = Field(default=0, ge=0)
    protest_events_count: int = Field(default=0, ge=0)
    diplomatic_events_count: int = Field(default=0, ge=0)
    economic_policy_events_count: int = Field(default=0, ge=0)
    threat_events_count: int = Field(default=0, ge=0)
    total_events_count: int = Field(default=0, ge=0)
    total_conflict_intensity: float = Field(default=0.0, ge=0.0)
    avg_goldstein: float = Field(default=0.0)
    weighted_goldstein: float = Field(default=0.0)
    conflict_event_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    # Regional conflict features
    europe_conflict: float = Field(default=0.0, ge=0.0)
    middle_east_conflict: float = Field(default=0.0, ge=0.0)
    asia_conflict: float = Field(default=0.0, ge=0.0)
    us_conflict: float = Field(default=0.0, ge=0.0)
    russia_conflict: float = Field(default=0.0, ge=0.0)

    # Rolling window event features (examples — full list generated dynamically)
    military_events_7d_avg: Optional[float] = None
    military_events_30d_avg: Optional[float] = None
    total_conflict_intensity_7d_avg: Optional[float] = None
    total_conflict_intensity_30d_avg: Optional[float] = None
    middle_east_conflict_7d_avg: Optional[float] = None
    avg_goldstein_7d_avg: Optional[float] = None

    # News features
    news_avg_sentiment: Optional[float] = Field(None, ge=-1.0, le=1.0)
    news_negative_count: Optional[int] = Field(None, ge=0)
    news_article_count: Optional[int] = Field(None, ge=0)
    news_avg_sentiment_7d_avg: Optional[float] = Field(None, ge=-1.0, le=1.0)

    # Macro features
    oil_price: Optional[float] = Field(None, gt=0)
    oil_change_pct: Optional[float] = None
    vix: Optional[float] = Field(None, ge=0)
    vix_change: Optional[float] = None
    fed_funds_rate: Optional[float] = Field(None, ge=0)
    yield_spread: Optional[float] = None
    usd_index: Optional[float] = Field(None, gt=0)
    gold_price: Optional[float] = Field(None, gt=0)
    gold_change_pct: Optional[float] = None

    # Sector-specific market features (LAGGED to prevent leakage)
    sector_return_1d_lag1: Optional[float] = None   # Yesterday's return
    sector_return_1d_lag2: Optional[float] = None   # 2 days ago
    sector_volatility_20d: Optional[float] = Field(None, ge=0)
    sector_volume_ratio: Optional[float] = Field(None, ge=0)
    sector_momentum_20d: Optional[float] = None
    sector_rsi_14: Optional[float] = Field(None, ge=0, le=100)

    # Interaction features (sector × signal)
    sector_signal_interaction: Optional[float] = None  # Primary interaction feature

    # TARGETS — FUTURE data, must be shifted during construction
    sector_return_3d: Optional[float] = None   # Return from t+1 to t+3
    sector_return_7d: Optional[float] = None   # Return from t+1 to t+7
    sector_direction_3d: Optional[int] = Field(None, ge=0, le=1)  # 1=up, 0=down
    sector_direction_7d: Optional[int] = Field(None, ge=0, le=1)

    model_config = {"extra": "allow"}  # Allow dynamic rolling feature columns
