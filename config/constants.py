"""
GEOSTOCKS — Constants
GDELT column names, CAMEO code mappings, region mappings.
These are reference data, not configurable settings.
"""

# ─────────────────────────────────────────────
# GDELT V2 Export Column Names (61 columns, no headers in raw files)
# Source: https://www.gdeltproject.org/data/lookups/CSV.header.dailyupdates.txt
# ─────────────────────────────────────────────
GDELT_COLUMNS: list[str] = [
    "GLOBALEVENTID",          # 0
    "SQLDATE",                # 1  — YYYYMMDD int
    "MonthYear",              # 2
    "Year",                   # 3
    "FractionDate",           # 4
    "Actor1Code",             # 5
    "Actor1Name",             # 6
    "Actor1CountryCode",      # 7  — CAMEO 3-letter
    "Actor1KnownGroupCode",   # 8
    "Actor1EthnicCode",       # 9
    "Actor1Religion1Code",    # 10
    "Actor1Religion2Code",    # 11
    "Actor1Type1Code",        # 12
    "Actor1Type2Code",        # 13
    "Actor1Type3Code",        # 14
    "Actor2Code",             # 15
    "Actor2Name",             # 16
    "Actor2CountryCode",      # 17  — CAMEO 3-letter
    "Actor2KnownGroupCode",   # 18
    "Actor2EthnicCode",       # 19
    "Actor2Religion1Code",    # 20
    "Actor2Religion2Code",    # 21
    "Actor2Type1Code",        # 22
    "Actor2Type2Code",        # 23
    "Actor2Type3Code",        # 24
    "IsRootEvent",            # 25  — 1=root event, 0=duplicate
    "EventCode",              # 26  — Full CAMEO code
    "EventBaseCode",          # 27
    "EventRootCode",          # 28  — 2-digit top-level category
    "QuadClass",              # 29  — 1=Verbal Coop, 2=Material Coop, 3=Verbal Conflict, 4=Material Conflict
    "GoldsteinScale",         # 30  — -10.0 to +10.0
    "NumMentions",            # 31
    "NumSources",             # 32
    "NumArticles",            # 33
    "AvgTone",                # 34  — -100 to +100
    "Actor1Geo_Type",         # 35
    "Actor1Geo_FullName",     # 36
    "Actor1Geo_CountryCode",  # 37  — FIPS 2-letter (NOT same as CAMEO or ISO)
    "Actor1Geo_ADM1Code",     # 38
    "Actor1Geo_ADM2Code",     # 39
    "Actor1Geo_Lat",          # 40
    "Actor1Geo_Long",         # 41
    "Actor1Geo_FeatureID",    # 42
    "Actor2Geo_Type",         # 43
    "Actor2Geo_FullName",     # 44
    "Actor2Geo_CountryCode",  # 45  — FIPS 2-letter
    "Actor2Geo_ADM1Code",     # 46
    "Actor2Geo_ADM2Code",     # 47
    "Actor2Geo_Lat",          # 48
    "Actor2Geo_Long",         # 49
    "Actor2Geo_FeatureID",    # 50
    "ActionGeo_Type",         # 51
    "ActionGeo_FullName",     # 52
    "ActionGeo_CountryCode",  # 53  — FIPS 2-letter — PRIMARY GEO FIELD
    "ActionGeo_ADM1Code",     # 54
    "ActionGeo_ADM2Code",     # 55
    "ActionGeo_Lat",          # 56
    "ActionGeo_Long",         # 57
    "ActionGeo_FeatureID",    # 58
    "DATEADDED",              # 59  — YYYYMMDDHHMMSS when GDELT processed this
    "SOURCEURL",              # 60  — Article URL
]

assert len(GDELT_COLUMNS) == 61, "GDELT_COLUMNS must have exactly 61 entries"

# Columns we actually keep after parsing (drop redundant/useless ones)
GDELT_KEEP_COLUMNS: list[str] = [
    "GLOBALEVENTID",
    "SQLDATE",
    "Actor1CountryCode",
    "Actor2CountryCode",
    "IsRootEvent",
    "EventCode",
    "EventBaseCode",
    "EventRootCode",
    "QuadClass",
    "GoldsteinScale",
    "NumMentions",
    "NumSources",
    "NumArticles",
    "AvgTone",
    "ActionGeo_CountryCode",
    "ActionGeo_Lat",
    "ActionGeo_Long",
    "ActionGeo_FullName",
    "DATEADDED",
    "SOURCEURL",
]

# Numeric columns that need type conversion from string
GDELT_NUMERIC_COLUMNS: list[str] = [
    "GLOBALEVENTID",
    "SQLDATE",
    "IsRootEvent",
    "QuadClass",
    "GoldsteinScale",
    "NumMentions",
    "NumSources",
    "NumArticles",
    "AvgTone",
    "ActionGeo_Lat",
    "ActionGeo_Long",
    "DATEADDED",
]

# ─────────────────────────────────────────────
# CAMEO Event Code → Category Mapping
# Source: http://data.gdeltproject.org/documentation/CAMEO.Manual.1.1b3.pdf
# ─────────────────────────────────────────────
CAMEO_EVENT_CATEGORIES: dict[str, list[str]] = {
    "military": ["18", "19", "20"],           # Assault, Fight, Use conventional force/threaten
    "sanctions": ["16"],                       # Reduce relations (includes economic sanctions)
    "protests": ["14"],                        # Protest
    "diplomatic": ["04", "05", "06"],          # Consult, Diplomatic cooperation, Material cooperation
    "economic_policy": ["07", "08", "09"],     # Provide aid, Yield, Investigate
    "threats": ["13", "15", "17"],             # Threaten, Exhibit force, Coerce
    "cooperation": ["01", "02", "03", "10"],   # Statements, Appeals, Express intent, Demand
}

# Reverse mapping: root code → category name (built automatically)
CAMEO_ROOT_TO_CATEGORY: dict[str, str] = {}
for _cat, _codes in CAMEO_EVENT_CATEGORIES.items():
    for _code in _codes:
        CAMEO_ROOT_TO_CATEGORY[_code] = _cat

def get_event_category(event_root_code: str) -> str:
    """Map a CAMEO EventRootCode to our category name.
    Accepts both zero-padded ('02') and unpadded ('2') codes.
    """
    code = str(event_root_code).strip().zfill(2)
    return CAMEO_ROOT_TO_CATEGORY.get(code, "other")


# ─────────────────────────────────────────────
# FIPS Country Code → Region Mapping
# NOTE: GDELT Geo fields use FIPS codes, NOT ISO or CAMEO codes
# FIPS notable differences: GM=Germany, UP=Ukraine, RS=Russia, IZ=Iraq
# ─────────────────────────────────────────────
FIPS_TO_REGION: dict[str, str] = {
    # North America
    "US": "north_america",
    "CA": "north_america",
    "MX": "north_america",

    # Europe
    "UK": "europe",
    "FR": "europe",
    "GM": "europe",   # Germany (FIPS)
    "IT": "europe",
    "SP": "europe",   # Spain (FIPS)
    "PL": "europe",
    "UP": "europe",   # Ukraine (FIPS)
    "EN": "europe",   # Estonia
    "LG": "europe",   # Latvia
    "LH": "europe",   # Lithuania
    "FI": "europe",   # Finland
    "SW": "europe",   # Sweden (FIPS)
    "NO": "europe",   # Norway
    "DA": "europe",   # Denmark (FIPS)
    "NL": "europe",   # Netherlands (FIPS)
    "BE": "europe",   # Belgium
    "AU": "europe",   # Austria (FIPS — not Australia, that's AS)
    "SZ": "europe",   # Switzerland (FIPS)
    "GR": "europe",   # Greece
    "PO": "europe",   # Portugal (FIPS)
    "HU": "europe",   # Hungary
    "EZ": "europe",   # Czech Republic (FIPS)
    "RO": "europe",   # Romania
    "BU": "europe",   # Bulgaria (FIPS)
    "HR": "europe",   # Croatia
    "RI": "europe",   # Serbia (FIPS)
    "MK": "europe",   # Macedonia

    # Russia / Former Soviet
    "RS": "russia",   # Russia (FIPS)
    "AJ": "russia",   # Azerbaijan (FIPS)
    "AM": "russia",   # Armenia
    "GG": "russia",   # Georgia (country, FIPS)
    "KZ": "russia",   # Kazakhstan
    "UZ": "russia",   # Uzbekistan

    # Middle East
    "IR": "middle_east",   # Iran (FIPS)
    "IS": "middle_east",   # Israel (FIPS)
    "SA": "middle_east",   # Saudi Arabia (FIPS)
    "IZ": "middle_east",   # Iraq (FIPS)
    "SY": "middle_east",   # Syria (FIPS)
    "TU": "middle_east",   # Turkey (FIPS)
    "LE": "middle_east",   # Lebanon (FIPS)
    "YM": "middle_east",   # Yemen (FIPS)
    "JO": "middle_east",   # Jordan
    "KU": "middle_east",   # Kuwait (FIPS)
    "AE": "middle_east",   # UAE
    "QA": "middle_east",   # Qatar
    "BA": "middle_east",   # Bahrain
    "MU": "middle_east",   # Oman (FIPS)
    "GZ": "middle_east",   # Gaza Strip (FIPS)
    "WE": "middle_east",   # West Bank (FIPS)
    "EG": "middle_east",   # Egypt

    # Asia-Pacific
    "CH": "asia",   # China (FIPS)
    "JA": "asia",   # Japan (FIPS)
    "KS": "asia",   # South Korea (FIPS)
    "KN": "asia",   # North Korea (FIPS)
    "IN": "asia",   # India (FIPS)
    "TW": "asia",   # Taiwan (FIPS)
    "TH": "asia",   # Thailand (FIPS)
    "VM": "asia",   # Vietnam (FIPS)
    "MY": "asia",   # Malaysia (FIPS)
    "ID": "asia",   # Indonesia (FIPS)
    "PH": "asia",   # Philippines (FIPS)
    "BM": "asia",   # Burma/Myanmar (FIPS)
    "SN": "asia",   # Singapore (FIPS)
    "AS": "asia",   # Australia (FIPS)
    "NZ": "asia",   # New Zealand (FIPS)
    "PK": "asia",   # Pakistan (FIPS)
    "AF": "asia",   # Afghanistan (FIPS)
    "BD": "asia",   # Bangladesh (FIPS)

    # Africa
    "NI": "africa",   # Nigeria (FIPS)
    "ET": "africa",   # Ethiopia (FIPS)
    "SU": "africa",   # Sudan (FIPS)
    "SO": "africa",   # Somalia (FIPS)
    "LY": "africa",   # Libya (FIPS)
    "MO": "africa",   # Morocco (FIPS)
    "SF": "africa",   # South Africa (FIPS)
    "UG": "africa",   # Uganda
    "CG": "africa",   # Congo
}

def get_region(fips_country_code: str) -> str:
    """Map a FIPS 2-letter country code to our region name."""
    if not fips_country_code or not isinstance(fips_country_code, str):
        return "unknown"
    return FIPS_TO_REGION.get(fips_country_code.strip().upper(), "other")


# ─────────────────────────────────────────────
# Sentiment Classification Thresholds  (W-009 fix)
# Used consistently across news_pipeline.py and feature_engineering.py.
# VADER scores range from -1.0 (most negative) to +1.0 (most positive).
# ─────────────────────────────────────────────

# Article-level classification (used in aggregate_daily_news counts)
SENTIMENT_NEG_THRESHOLD: float = -0.3   # score < this → "negative" article
SENTIMENT_POS_THRESHOLD: float = 0.3    # score > this → "positive" article

# VADER neutral band (scores between these are considered neutral)
SENTIMENT_NEUTRAL_LOW: float = -0.05
SENTIMENT_NEUTRAL_HIGH: float = 0.05


# ─────────────────────────────────────────────
# CAMEO Actor Type Codes (for filtering / context)
# ─────────────────────────────────────────────
MILITARY_ACTOR_TYPES: set[str] = {"MIL", "REB", "SEP", "SPY", "HRI", "MOB"}
GOVERNMENT_ACTOR_TYPES: set[str] = {"GOV", "LEG", "JUD", "ELI", "IGO", "NGO"}
ECONOMIC_ACTOR_TYPES: set[str] = {"BUS", "MNC", "ENV", "MED", "EDU"}


# ─────────────────────────────────────────────
# Sector–Geopolitical Signal Mapping
# Used to build interaction features in the training dataset
# ─────────────────────────────────────────────
SECTOR_SIGNAL_INTERACTIONS: dict[str, list[str]] = {
    "energy": ["oil_change_pct", "middle_east_conflict", "russia_conflict", "sanctions_events_count"],
    "defense": ["military_events_count", "total_conflict_intensity", "threat_events_count"],
    "airlines": ["oil_change_pct", "total_conflict_intensity", "protest_events_count"],
    "semiconductors": ["asia_conflict", "sanctions_events_count", "us_conflict"],
    "banking": ["fed_funds_rate", "yield_spread", "economic_policy_events_count", "us_conflict"],
}
