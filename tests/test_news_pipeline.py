"""
Tests for pipelines/news_pipeline.py
=====================================
All tests are fully mocked — no network calls required.

Classes
-------
- TestLoadApiKey            (3 tests)
- TestComputeSentiment      (5 tests)
- TestExtractEntities       (5 tests)
- TestComputeImportanceScore(5 tests)
- TestParseGuardianArticle  (5 tests)
- TestFetchGuardianArticles (5 tests)
- TestBuildNewsTable        (7 tests)

Total: 35 tests
"""

from __future__ import annotations

import hashlib
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from pipelines.news_pipeline import (
    _parse_guardian_article,
    build_news_table,
    compute_importance_score,
    compute_sentiment,
    extract_entities,
    fetch_guardian_articles,
    load_api_key,
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def sample_raw_article():
    return {
        "webUrl": "https://www.theguardian.com/world/2025/01/05/us-sanctions-russia",
        "webPublicationDate": "2025-01-05T12:00:00Z",
        "webTitle": "US imposes new sanctions on Russia over Ukraine war",
        "sectionId": "world",
        "fields": {
            "headline": "US imposes new sanctions on Russia over Ukraine war",
            "trailText": "The Biden administration announced sweeping sanctions targeting Russian oil exports.",
        },
        "_query": "sanctions",
    }


@pytest.fixture
def guardian_page_response():
    """Mock a single-page Guardian API response with 2 results."""
    return {
        "response": {
            "status": "ok",
            "total": 2,
            "pages": 1,
            "currentPage": 1,
            "results": [
                {
                    "webUrl": "https://www.theguardian.com/world/2025/01/01/article-a",
                    "webPublicationDate": "2025-01-01T08:00:00Z",
                    "webTitle": "Trade war escalates between US and China",
                    "sectionId": "world",
                    "fields": {"headline": "Trade war escalates", "trailText": "Tariffs rise."},
                },
                {
                    "webUrl": "https://www.theguardian.com/business/2025/01/02/article-b",
                    "webPublicationDate": "2025-01-02T09:00:00Z",
                    "webTitle": "Federal Reserve holds interest rates steady",
                    "sectionId": "business",
                    "fields": {"headline": "Fed holds rates", "trailText": "Inflation concerns."},
                },
            ],
        }
    }


# ─────────────────────────────────────────────────────────────
# TestLoadApiKey
# ─────────────────────────────────────────────────────────────

class TestLoadApiKey:
    def test_returns_key_when_set(self):
        with patch.dict("os.environ", {"GUARDIAN_API_KEY": "test-key-123"}):
            key = load_api_key()
        assert key == "test-key-123"

    def test_strips_whitespace(self):
        with patch.dict("os.environ", {"GUARDIAN_API_KEY": "  my-key  "}):
            key = load_api_key()
        assert key == "my-key"

    def test_raises_when_missing(self):
        with patch.dict("os.environ", {}, clear=True):
            with patch("os.getenv", return_value=""):
                with pytest.raises(ValueError, match="GUARDIAN_API_KEY not set"):
                    load_api_key()


# ─────────────────────────────────────────────────────────────
# TestComputeSentiment
# ─────────────────────────────────────────────────────────────

class TestComputeSentiment:
    def test_returns_four_keys(self):
        result = compute_sentiment("The market crashed severely today.")
        # W-001 fix: headline_sentiment is now a 5th key (separate headline score)
        assert {
            "sentiment_score", "sentiment_positive", "sentiment_negative",
            "sentiment_neutral", "headline_sentiment"
        }.issubset(set(result.keys()))

    def test_negative_text_has_negative_compound(self):
        result = compute_sentiment("Devastating military conflict kills thousands.")
        assert result["sentiment_score"] < 0

    def test_positive_text_has_positive_compound(self):
        result = compute_sentiment("Peace deal reached, markets rally strongly.")
        assert result["sentiment_score"] > 0

    def test_empty_string_returns_neutral(self):
        result = compute_sentiment("")
        assert result["sentiment_score"] == 0.0
        assert result["sentiment_neutral"] == 1.0

    def test_scores_are_rounded_to_4dp(self):
        result = compute_sentiment("Sanctions imposed on Russia.")
        for val in result.values():
            # no more than 4 decimal places
            assert round(val, 4) == val


# ─────────────────────────────────────────────────────────────
# TestExtractEntities
# ─────────────────────────────────────────────────────────────

class TestExtractEntities:
    def test_returns_three_keys(self):
        result = extract_entities("US imposes sanctions on Russia.")
        assert set(result.keys()) == {"countries", "sectors", "geopolitical_keywords"}

    def test_detects_country(self):
        result = extract_entities("Russia and China signed a deal.")
        assert "Russia" in result["countries"]
        assert "China" in result["countries"]

    def test_detects_energy_sector(self):
        result = extract_entities("OPEC cuts oil production to boost prices.")
        assert "energy" in result["sectors"]

    def test_detects_defense_sector(self):
        result = extract_entities("NATO increases defense spending and military aid.")
        assert "defense" in result["sectors"]

    def test_empty_text_returns_empty_lists(self):
        result = extract_entities("")
        assert result["countries"] == []
        assert result["sectors"] == []
        assert result["geopolitical_keywords"] == []


# ─────────────────────────────────────────────────────────────
# TestComputeImportanceScore
# ─────────────────────────────────────────────────────────────

class TestComputeImportanceScore:
    def test_returns_float_between_0_and_1(self):
        score = compute_importance_score(
            headline="US sanctions Russia",
            summary="Sweeping trade sanctions announced.",
            sentiment_score=-0.8,
            section="world",
            sectors=["energy"],
            geopolitical_keywords=["sanctions", "trade war"],
        )
        assert 0.0 <= score <= 1.0

    def test_high_importance_trigger_words_raise_score(self):
        score_high = compute_importance_score(
            "Nuclear war sanctions invasion attack", "crisis collapse",
            -0.9, "world", ["defense", "energy"], ["sanctions", "nuclear"]
        )
        score_low = compute_importance_score(
            "Annual report released", "Quarterly earnings.",
            0.1, "other", [], []
        )
        assert score_high > score_low

    def test_world_section_adds_score(self):
        score_world = compute_importance_score("Trade conflict", "", -0.3, "world", [], [])
        score_other = compute_importance_score("Trade conflict", "", -0.3, "other", [], [])
        assert score_world > score_other

    def test_score_is_capped_at_1(self):
        score = compute_importance_score(
            "nuclear war sanctions invasion attack ceasefire crisis",
            "collapse default ban embargo",
            -1.0, "world", ["energy", "defense", "airlines"], ["sanctions"] * 10
        )
        assert score <= 1.0

    def test_zero_signals_gives_low_score(self):
        score = compute_importance_score("", "", 0.0, "other", [], [])
        assert score == 0.0


# ─────────────────────────────────────────────────────────────
# TestParseGuardianArticle
# ─────────────────────────────────────────────────────────────

class TestParseGuardianArticle:
    def test_returns_dict_with_required_keys(self, sample_raw_article):
        row = _parse_guardian_article(sample_raw_article)
        assert row is not None
        required = {
            "article_id", "publish_date", "source", "headline", "summary",
            "url", "section", "query_matched", "sentiment_score",
            "sentiment_positive", "sentiment_negative", "sentiment_neutral",
            "importance_score", "countries", "sectors", "geopolitical_keywords",
        }
        assert required.issubset(set(row.keys()))

    def test_source_is_guardian(self, sample_raw_article):
        row = _parse_guardian_article(sample_raw_article)
        assert row["source"] == "guardian"

    def test_article_id_is_md5_hash(self, sample_raw_article):
        row = _parse_guardian_article(sample_raw_article)
        expected = hashlib.md5(sample_raw_article["webUrl"].encode()).hexdigest()[:16]
        assert row["article_id"] == expected

    def test_publish_date_is_timestamp(self, sample_raw_article):
        row = _parse_guardian_article(sample_raw_article)
        assert isinstance(row["publish_date"], pd.Timestamp)

    def test_returns_none_for_missing_url(self):
        article = {"webPublicationDate": "2025-01-01T00:00:00Z", "webTitle": "Test"}
        row = _parse_guardian_article(article)
        assert row is None


# ─────────────────────────────────────────────────────────────
# TestFetchGuardianArticles
# ─────────────────────────────────────────────────────────────

class TestFetchGuardianArticles:
    def test_returns_list_of_articles(self, guardian_page_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = guardian_page_response
        mock_resp.raise_for_status.return_value = None

        with patch("requests.get", return_value=mock_resp):
            results = fetch_guardian_articles(
                "trade war", date(2025, 1, 1), date(2025, 1, 7), "fake-key"
            )
        assert len(results) == 2

    def test_returns_empty_list_on_network_error(self):
        with patch("requests.get", side_effect=Exception("connection refused")):
            results = fetch_guardian_articles(
                "sanctions", date(2025, 1, 1), date(2025, 1, 7), "fake-key"
            )
        assert results == []

    def test_paginates_when_multiple_pages(self):
        page1 = {
            "response": {
                "status": "ok", "total": 3, "pages": 2, "currentPage": 1,
                "results": [{"webUrl": f"http://example.com/{i}", "webPublicationDate": "2025-01-01T00:00:00Z", "webTitle": f"Article {i}", "sectionId": "world", "fields": {}} for i in range(2)],
            }
        }
        page2 = {
            "response": {
                "status": "ok", "total": 3, "pages": 2, "currentPage": 2,
                "results": [{"webUrl": "http://example.com/2", "webPublicationDate": "2025-01-02T00:00:00Z", "webTitle": "Article 2", "sectionId": "world", "fields": {}}],
            }
        }
        responses = [MagicMock(), MagicMock()]
        responses[0].json.return_value = page1
        responses[0].raise_for_status.return_value = None
        responses[1].json.return_value = page2
        responses[1].raise_for_status.return_value = None

        with patch("requests.get", side_effect=responses):
            with patch("time.sleep"):
                results = fetch_guardian_articles(
                    "sanctions", date(2025, 1, 1), date(2025, 1, 7), "fake-key"
                )
        assert len(results) == 3

    def test_respects_max_pages_cap(self):
        # Returns pages=999 but we cap at max_pages=1
        page = {
            "response": {
                "status": "ok", "total": 999, "pages": 999, "currentPage": 1,
                "results": [{"webUrl": "http://example.com/0", "webPublicationDate": "2025-01-01T00:00:00Z", "webTitle": "X", "sectionId": "world", "fields": {}}],
            }
        }
        mock_resp = MagicMock()
        mock_resp.json.return_value = page
        mock_resp.raise_for_status.return_value = None

        with patch("requests.get", return_value=mock_resp):
            results = fetch_guardian_articles(
                "oil", date(2025, 1, 1), date(2025, 1, 7), "fake-key", max_pages=1
            )
        assert len(results) == 1

    def test_handles_non_ok_status_gracefully(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": {"status": "error", "message": "Invalid key"}}
        mock_resp.raise_for_status.return_value = None

        with patch("requests.get", return_value=mock_resp):
            results = fetch_guardian_articles(
                "NATO", date(2025, 1, 1), date(2025, 1, 7), "bad-key"
            )
        assert results == []


# ─────────────────────────────────────────────────────────────
# TestBuildNewsTable
# ─────────────────────────────────────────────────────────────

class TestBuildNewsTable:
    """Integration tests for build_news_table — fully mocked."""

    def _make_mock_articles(self, n: int = 5) -> list[dict]:
        return [
            {
                "webUrl": f"https://www.theguardian.com/world/2025/01/0{i+1}/article",
                "webPublicationDate": f"2025-01-0{i+1}T10:00:00Z",
                "webTitle": f"Sanctions and military conflict article {i}",
                "sectionId": "world",
                "fields": {
                    "headline": f"US imposes sanctions on Russia #{i}",
                    "trailText": "Major geopolitical event with oil and defense implications.",
                },
                "_query": "sanctions",
            }
            for i in range(n)
        ]

    def test_returns_dataframe(self, tmp_path):
        articles = self._make_mock_articles(3)
        with patch("pipelines.news_pipeline.fetch_all_guardian_articles", return_value=articles):
            with patch("pipelines.news_pipeline.load_api_key", return_value="fake-key"):
                df = build_news_table(
                    from_date=date(2025, 1, 1),
                    to_date=date(2025, 1, 9),
                    output_path=tmp_path / "news.parquet",
                    force=True,
                )
        assert isinstance(df, pd.DataFrame)

    def test_output_has_required_columns(self, tmp_path):
        articles = self._make_mock_articles(3)
        with patch("pipelines.news_pipeline.fetch_all_guardian_articles", return_value=articles):
            with patch("pipelines.news_pipeline.load_api_key", return_value="fake-key"):
                df = build_news_table(
                    from_date=date(2025, 1, 1),
                    to_date=date(2025, 1, 9),
                    output_path=tmp_path / "news.parquet",
                    force=True,
                )
        required = {
            "article_id", "publish_date", "source", "headline", "summary",
            "url", "sentiment_score", "importance_score", "countries", "sectors",
        }
        assert required.issubset(set(df.columns))

    def test_saves_parquet_file(self, tmp_path):
        articles = self._make_mock_articles(3)
        out = tmp_path / "news.parquet"
        with patch("pipelines.news_pipeline.fetch_all_guardian_articles", return_value=articles):
            with patch("pipelines.news_pipeline.load_api_key", return_value="fake-key"):
                build_news_table(
                    from_date=date(2025, 1, 1),
                    to_date=date(2025, 1, 9),
                    output_path=out,
                    force=True,
                )
        assert out.exists()

    def test_skips_download_when_force_false_and_file_exists(self, tmp_path):
        out = tmp_path / "news.parquet"
        # Pre-create a fake parquet
        pd.DataFrame({"article_id": ["abc"], "publish_date": [pd.Timestamp("2025-01-01")]}).to_parquet(out)

        with patch("pipelines.news_pipeline.fetch_all_guardian_articles") as mock_fetch:
            build_news_table(output_path=out, force=False)
            mock_fetch.assert_not_called()

    def test_force_true_redownloads_even_if_file_exists(self, tmp_path):
        out = tmp_path / "news.parquet"
        pd.DataFrame({"article_id": ["abc"]}).to_parquet(out)

        articles = self._make_mock_articles(2)
        with patch("pipelines.news_pipeline.fetch_all_guardian_articles", return_value=articles) as mock_fetch:
            with patch("pipelines.news_pipeline.load_api_key", return_value="fake-key"):
                build_news_table(
                    from_date=date(2025, 1, 1),
                    to_date=date(2025, 1, 9),
                    output_path=out,
                    force=True,
                )
            mock_fetch.assert_called_once()

    def test_publish_date_is_datetime(self, tmp_path):
        articles = self._make_mock_articles(2)
        with patch("pipelines.news_pipeline.fetch_all_guardian_articles", return_value=articles):
            with patch("pipelines.news_pipeline.load_api_key", return_value="fake-key"):
                df = build_news_table(
                    from_date=date(2025, 1, 1),
                    to_date=date(2025, 1, 9),
                    output_path=tmp_path / "news.parquet",
                    force=True,
                )
        assert pd.api.types.is_datetime64_any_dtype(df["publish_date"])

    def test_raises_if_no_articles_fetched(self, tmp_path):
        with patch("pipelines.news_pipeline.fetch_all_guardian_articles", return_value=[]):
            with patch("pipelines.news_pipeline.load_api_key", return_value="fake-key"):
                with pytest.raises(RuntimeError, match="No articles fetched"):
                    build_news_table(
                        from_date=date(2025, 1, 1),
                        to_date=date(2025, 1, 9),
                        output_path=tmp_path / "news.parquet",
                        force=True,
                    )
