"""
GEOSTOCKS — Pydantic Schemas for GDELT Event Data
All data crossing function boundaries must be validated against these schemas.
"""

from datetime import date
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


EventCategory = Literal[
    "military", "sanctions", "protests", "diplomatic",
    "economic_policy", "threats", "cooperation", "other"
]

RegionName = Literal[
    "north_america", "europe", "russia", "middle_east",
    "asia", "africa", "other", "unknown"
]


class RawGdeltRow(BaseModel):
    """
    Represents a single parsed row from a GDELT V2 export file
    before cleaning. All fields are optional because raw data is messy.
    """
    GLOBALEVENTID: Optional[int] = None
    SQLDATE: Optional[int] = None
    Actor1CountryCode: Optional[str] = None
    Actor2CountryCode: Optional[str] = None
    IsRootEvent: Optional[int] = None
    EventCode: Optional[str] = None
    EventBaseCode: Optional[str] = None
    EventRootCode: Optional[str] = None
    QuadClass: Optional[int] = None
    GoldsteinScale: Optional[float] = None
    NumMentions: Optional[int] = None
    NumSources: Optional[int] = None
    NumArticles: Optional[int] = None
    AvgTone: Optional[float] = None
    ActionGeo_CountryCode: Optional[str] = None
    ActionGeo_Lat: Optional[float] = None
    ActionGeo_Long: Optional[float] = None
    ActionGeo_FullName: Optional[str] = None
    DATEADDED: Optional[int] = None
    SOURCEURL: Optional[str] = None

    model_config = {"extra": "ignore"}


class CleanedEvent(BaseModel):
    """
    A validated, cleaned GDELT event ready for feature engineering.
    All required fields are present and properly typed.
    """
    event_id: int = Field(..., description="GLOBALEVENTID — unique identifier")
    event_date: date = Field(..., description="Parsed from SQLDATE (YYYYMMDD → date)")
    event_type: EventCategory = Field(..., description="CAMEO category")
    event_code: str = Field(..., description="Raw CAMEO EventCode")
    event_root_code: str = Field(..., description="CAMEO EventRootCode (2 digits)")
    quad_class: int = Field(..., ge=1, le=4, description="1=Verbal Coop → 4=Material Conflict")
    goldstein_score: float = Field(..., ge=-10.0, le=10.0)
    tone_score: float = Field(..., description="AvgTone from GDELT")
    mention_count: int = Field(..., ge=0)
    source_count: int = Field(..., ge=0)
    actor1_country: Optional[str] = Field(None, description="CAMEO 3-letter code")
    actor2_country: Optional[str] = Field(None, description="CAMEO 3-letter code")
    action_country: Optional[str] = Field(None, description="FIPS 2-letter code")
    region: RegionName = Field(..., description="Mapped from FIPS action country code")
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    conflict_intensity: float = Field(
        ...,
        ge=0.0,
        description="abs(GoldsteinScale) when QuadClass is 3 or 4, else 0"
    )
    cooperation_intensity: float = Field(
        ...,
        ge=0.0,
        description="GoldsteinScale when QuadClass is 1 or 2, else 0"
    )
    source_url: Optional[str] = None

    @field_validator("event_root_code")
    @classmethod
    def validate_root_code(cls, v: str) -> str:
        if not v.isdigit():
            raise ValueError(f"EventRootCode must be numeric string, got: {v}")
        return v.zfill(2)  # Ensure zero-padded: '4' → '04'

    @model_validator(mode="after")
    def validate_intensities(self) -> "CleanedEvent":
        if self.quad_class in (3, 4):
            expected = abs(self.goldstein_score)
            if abs(self.conflict_intensity - expected) > 0.01:
                raise ValueError(
                    f"conflict_intensity {self.conflict_intensity} "
                    f"should be {expected} for QuadClass {self.quad_class}"
                )
        else:
            if self.conflict_intensity != 0.0:
                raise ValueError("conflict_intensity must be 0 for non-conflict events")
        return self

    model_config = {"extra": "forbid"}


class DailyEventAggregation(BaseModel):
    """
    Aggregated geopolitical signals for a single date.
    One row per date in the aggregated.parquet feature table.
    """
    date: date

    # Event counts by category
    military_events_count: int = Field(default=0, ge=0)
    sanctions_events_count: int = Field(default=0, ge=0)
    protest_events_count: int = Field(default=0, ge=0)
    diplomatic_events_count: int = Field(default=0, ge=0)
    economic_policy_events_count: int = Field(default=0, ge=0)
    threat_events_count: int = Field(default=0, ge=0)
    total_events_count: int = Field(default=0, ge=0)

    # Goldstein and tone scores
    avg_goldstein: float = Field(default=0.0)
    min_goldstein: float = Field(default=0.0)
    max_goldstein: float = Field(default=0.0)
    weighted_goldstein: float = Field(default=0.0, description="Mention-weighted avg")
    avg_tone: float = Field(default=0.0)
    min_tone: float = Field(default=0.0)

    # Conflict vs. cooperation ratios
    conflict_event_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    material_conflict_count: int = Field(default=0, ge=0)
    total_conflict_intensity: float = Field(default=0.0, ge=0.0)
    total_cooperation_intensity: float = Field(default=0.0, ge=0.0)

    # Mention metrics
    total_mentions: int = Field(default=0, ge=0)
    max_mentions_single_event: int = Field(default=0, ge=0)

    # Regional conflict scores
    europe_conflict: float = Field(default=0.0, ge=0.0)
    middle_east_conflict: float = Field(default=0.0, ge=0.0)
    asia_conflict: float = Field(default=0.0, ge=0.0)
    us_conflict: float = Field(default=0.0, ge=0.0)
    russia_conflict: float = Field(default=0.0, ge=0.0)
    africa_conflict: float = Field(default=0.0, ge=0.0)

    model_config = {"extra": "forbid"}
