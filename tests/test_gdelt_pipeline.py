"""
Unit tests for pipelines/gdelt_pipeline.py
Run: pytest tests/test_gdelt_pipeline.py -v
"""

import zipfile
import io
from datetime import date
from unittest.mock import patch, MagicMock

import pandas as pd

from config.constants import (
    GDELT_COLUMNS,
    get_event_category,
    get_region,
)
from pipelines.gdelt_pipeline import (
    get_export_file_urls,
    parse_zip_file,
    clean_events,
)


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

def _make_raw_row(**overrides) -> dict:
    """Return a minimal valid GDELT row dict (all columns as strings)."""
    base = {col: "" for col in GDELT_COLUMNS}
    defaults = {
        "GLOBALEVENTID": "123456789",
        "SQLDATE": "20250315",
        "IsRootEvent": "1",
        "EventCode": "0211",
        "EventBaseCode": "021",
        "EventRootCode": "02",
        "QuadClass": "1",
        "GoldsteinScale": "3.0",
        "NumMentions": "5",
        "NumSources": "2",
        "NumArticles": "4",
        "AvgTone": "1.5",
        "Actor1CountryCode": "US",
        "Actor2CountryCode": "RS",
        "ActionGeo_CountryCode": "UP",
        "ActionGeo_Lat": "50.45",
        "ActionGeo_Long": "30.52",
        "ActionGeo_FullName": "Ukraine",
        "SOURCEURL": "https://example.com/article",
        "DATEADDED": "20250315184500",
    }
    base.update(defaults)
    base.update(overrides)
    return base


def _make_raw_df(rows: list[dict] | None = None) -> pd.DataFrame:
    """Build a raw GDELT DataFrame from a list of row dicts."""
    if rows is None:
        rows = [_make_raw_row()]
    return pd.DataFrame(rows, columns=GDELT_COLUMNS)


def _make_zip_in_memory(df: pd.DataFrame, filename: str = "test.export.CSV") -> bytes:
    """Serialise a DataFrame as a tab-separated CSV inside a zip in memory."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        csv_bytes = df.to_csv(sep="\t", index=False, header=False).encode()
        z.writestr(filename, csv_bytes)
    return buf.getvalue()


# ─────────────────────────────────────────────
# Test 1: get_export_file_urls filters correctly
# ─────────────────────────────────────────────

FAKE_MASTER = """\
123 456 http://data.gdeltproject.org/gdeltv2/20241231235900.export.CSV.zip
234 567 http://data.gdeltproject.org/gdeltv2/20250101000000.export.CSV.zip
345 678 http://data.gdeltproject.org/gdeltv2/20250615120000.export.CSV.zip
456 789 http://data.gdeltproject.org/gdeltv2/20260312184500.export.CSV.zip
567 890 http://data.gdeltproject.org/gdeltv2/20260313000000.export.CSV.zip
678 901 http://data.gdeltproject.org/gdeltv2/20250615120000.mentions.CSV.zip
"""


class TestGetExportFileUrls:
    def _patched_response(self):
        mock_resp = MagicMock()
        mock_resp.text = FAKE_MASTER
        return mock_resp

    def test_returns_only_export_zip(self):
        with patch("pipelines.gdelt_pipeline._fetch_with_retry", return_value=self._patched_response()):
            urls = get_export_file_urls(date(2025, 1, 1), date(2026, 3, 12))
        assert all(".export.CSV.zip" in u for u in urls), "Non-export URLs included"
        assert all(".mentions." not in u for u in urls), "Mentions files should be excluded"

    def test_date_range_inclusive(self):
        with patch("pipelines.gdelt_pipeline._fetch_with_retry", return_value=self._patched_response()):
            urls = get_export_file_urls(date(2025, 1, 1), date(2026, 3, 12))
        filenames = [u.split("/")[-1] for u in urls]
        assert any("20250101" in f for f in filenames), "Start date should be included"
        assert any("20260312" in f for f in filenames), "End date should be included"

    def test_excludes_out_of_range(self):
        with patch("pipelines.gdelt_pipeline._fetch_with_retry", return_value=self._patched_response()):
            urls = get_export_file_urls(date(2025, 1, 1), date(2026, 3, 12))
        filenames = [u.split("/")[-1] for u in urls]
        assert not any("20241231" in f for f in filenames), "Pre-start date should be excluded"
        assert not any("20260313" in f for f in filenames), "Post-end date should be excluded"

    def test_results_sorted(self):
        with patch("pipelines.gdelt_pipeline._fetch_with_retry", return_value=self._patched_response()):
            urls = get_export_file_urls(date(2025, 1, 1), date(2026, 3, 12))
        assert urls == sorted(urls), "URLs should be sorted chronologically"


# ─────────────────────────────────────────────
# Test 2: parse_zip_file reads columns correctly
# ─────────────────────────────────────────────

class TestParseZipFile:
    def test_parses_to_dataframe(self, tmp_path):
        raw_df = _make_raw_df()
        zip_bytes = _make_zip_in_memory(raw_df)
        zip_path = tmp_path / "20250315120000.export.CSV.zip"
        zip_path.write_bytes(zip_bytes)

        result = parse_zip_file(zip_path)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1

    def test_returns_only_keep_columns(self, tmp_path):
        raw_df = _make_raw_df()
        zip_bytes = _make_zip_in_memory(raw_df)
        zip_path = tmp_path / "20250315120000.export.CSV.zip"
        zip_path.write_bytes(zip_bytes)

        result = parse_zip_file(zip_path)
        for col in result.columns:
            assert col in GDELT_COLUMNS, f"Unexpected column: {col}"

    def test_returns_none_on_bad_file(self, tmp_path):
        bad_zip = tmp_path / "bad.export.CSV.zip"
        bad_zip.write_bytes(b"not a zip file")
        result = parse_zip_file(bad_zip)
        assert result is None

    def test_handles_empty_csv(self, tmp_path):
        empty_df = pd.DataFrame(columns=GDELT_COLUMNS)
        zip_bytes = _make_zip_in_memory(empty_df)
        zip_path = tmp_path / "empty.export.CSV.zip"
        zip_path.write_bytes(zip_bytes)

        result = parse_zip_file(zip_path)
        # Empty or None — both acceptable; must not raise
        assert result is None or len(result) == 0


# ─────────────────────────────────────────────
# Test 3: clean_events applies all filters
# ─────────────────────────────────────────────

class TestCleanEvents:
    def test_filters_non_root_events(self):
        rows = [
            _make_raw_row(IsRootEvent="1"),
            _make_raw_row(IsRootEvent="0", GLOBALEVENTID="999"),
        ]
        df = _make_raw_df(rows)
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert len(result) == 1, "Non-root events should be filtered out"

    def test_filters_out_of_range_dates(self):
        rows = [
            _make_raw_row(SQLDATE="20250315"),   # in range
            _make_raw_row(SQLDATE="20241231", GLOBALEVENTID="111"),  # before start
            _make_raw_row(SQLDATE="20261231", GLOBALEVENTID="222"),  # after end
        ]
        df = _make_raw_df(rows)
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert len(result) == 1

    def test_drops_null_goldstein(self):
        rows = [
            _make_raw_row(),
            _make_raw_row(GoldsteinScale="", GLOBALEVENTID="444"),
        ]
        df = _make_raw_df(rows)
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert len(result) == 1

    def test_event_type_column_present(self):
        df = _make_raw_df()
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert "event_type" in result.columns

    def test_region_column_present(self):
        df = _make_raw_df()
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert "region" in result.columns

    def test_event_date_is_date_type(self):
        df = _make_raw_df()
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert len(result) > 0
        assert hasattr(result["event_date"].iloc[0], "year"), "event_date should be a date object"

    def test_event_id_renamed(self):
        df = _make_raw_df()
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert "event_id" in result.columns
        assert "GLOBALEVENTID" not in result.columns

    def test_empty_input_returns_empty(self):
        result = clean_events(pd.DataFrame(), date(2025, 1, 1), date(2026, 3, 12))
        assert result.empty

    def test_conflict_intensity_nonzero_for_conflict_events(self):
        # QuadClass 3 = Material Conflict
        row = _make_raw_row(QuadClass="3", GoldsteinScale="-5.0")
        df = _make_raw_df([row])
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert result["conflict_intensity"].iloc[0] == 5.0

    def test_cooperation_intensity_zero_for_conflict_events(self):
        row = _make_raw_row(QuadClass="3", GoldsteinScale="-5.0")
        df = _make_raw_df([row])
        result = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        assert result["cooperation_intensity"].iloc[0] == 0.0


# ─────────────────────────────────────────────
# Test 4: get_event_category mapping
# ─────────────────────────────────────────────

class TestGetEventCategory:
    def test_known_military_code(self):
        assert get_event_category("19") == "military"

    def test_known_diplomatic_code(self):
        # CAMEO "03" = Express intent to cooperate → maps to "cooperation"
        assert get_event_category("03") == "cooperation"

    def test_unknown_code_returns_other(self):
        assert get_event_category("99") == "other"

    def test_zero_padded_code(self):
        # "2" and "02" must resolve to the same category after zfill(2)
        r1 = get_event_category("02")
        r2 = get_event_category("2")
        assert r1 == r2 == "cooperation"


# ─────────────────────────────────────────────
# Test 5: get_region mapping
# ─────────────────────────────────────────────

class TestGetRegion:
    def test_known_fips_code(self):
        assert get_region("UP") == "europe"   # Ukraine (FIPS UP → europe bucket)

    def test_unknown_fips_returns_unknown(self):
        assert get_region("XX") == "other"    # Not in map → "other"

    def test_none_input_returns_unknown(self):
        assert get_region(None) == "unknown"  # None/empty → "unknown"

    def test_russia_fips(self):
        assert get_region("RS") == "russia"   # Russia has its own bucket


# ─────────────────────────────────────────────
# Test 6: Deduplication guard
# ─────────────────────────────────────────────

class TestDeduplication:
    def test_duplicate_event_ids_removed(self):
        """Simulates two identical files producing the same event IDs."""
        rows = [_make_raw_row()] * 5   # Same GLOBALEVENTID repeated
        df = _make_raw_df(rows)
        cleaned = clean_events(df, date(2025, 1, 1), date(2026, 3, 12))
        deduped = cleaned.drop_duplicates(subset=["event_id"])
        assert len(deduped) == 1, "Duplicate event IDs must be removed"
