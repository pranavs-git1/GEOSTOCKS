"""
GEOSTOCKS — Pydantic Schemas for News Article Data
"""

from datetime import date
from typing import Optional
from pydantic import BaseModel, Field


class NewsArticle(BaseModel):
    """
    A single news article with sentiment and metadata.
    """
    article_id: str = Field(..., description="SHA256 hash of URL")
    publish_date: date
    source: str = Field(..., description="'guardian' or 'marketaux'")
    headline: str
    summary: Optional[str] = None
    url: str

    # Sentiment (VADER)
    sentiment_score: float = Field(..., ge=-1.0, le=1.0, description="VADER compound")
    sentiment_positive: float = Field(..., ge=0.0, le=1.0)
    sentiment_negative: float = Field(..., ge=0.0, le=1.0)
    sentiment_neutral: float = Field(..., ge=0.0, le=1.0)

    # Importance
    importance_score: float = Field(..., ge=0.0, le=1.0)

    # Entities
    countries: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)
    sectors: list[str] = Field(default_factory=list)
    geopolitical_keywords: list[str] = Field(default_factory=list)

    model_config = {"extra": "forbid"}


class DailyNewsSummary(BaseModel):
    """
    Daily aggregated news sentiment features.
    """
    date: date

    news_avg_sentiment: float = Field(default=0.0, ge=-1.0, le=1.0)
    news_min_sentiment: float = Field(default=0.0, ge=-1.0, le=1.0)
    news_negative_count: int = Field(default=0, ge=0)
    news_positive_count: int = Field(default=0, ge=0)
    news_article_count: int = Field(default=0, ge=0)
    news_max_importance: float = Field(default=0.0, ge=0.0, le=1.0)
    news_avg_importance: float = Field(default=0.0, ge=0.0, le=1.0)

    model_config = {"extra": "forbid"}
