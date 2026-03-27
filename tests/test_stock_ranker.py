"""
Tests for models/stock_ranker.py
Session 11 — 34 tests covering:
  - _get_sector_snapshot (exact date, fallback, missing sector)
  - _score_tickers (weights, normalisation, empty input)
  - rank_tickers_in_sector (n_top, ordering, ETF exclusion, bad date)
  - generate_rankings (direction gate, confidence threshold, missing ensemble)
  - format_ranking_for_llm (schema, sector filter)
  - build_shap_top5_for_llm (ordering, length)
  - run_stock_ranker_backtest (returns DataFrame, columns, excess return)
  - ranker_backtest_summary (index, ordering, hit_rate)
  - overall_ranker_summary (keys, values in range)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.stock_ranker import (
    ETF_TICKERS,
    SECTORS,
    _get_sector_snapshot,
    _score_tickers,
    build_shap_top5_for_llm,
    format_ranking_for_llm,
    generate_rankings,
    overall_ranker_summary,
    rank_tickers_in_sector,
    ranker_backtest_summary,
    run_stock_ranker_backtest,
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

def _make_market_df() -> pd.DataFrame:
    """
    Minimal synthetic market DataFrame with 3 sectors × 4 tickers each.
    Dates: 2026-01-05 (Mon) and 2026-01-06.
    """
    rows = []
    sectors = ["defense", "energy", "airlines"]  # noqa: F841
    tickers = {
        "defense":  ["LMT", "RTX", "NOC", "GD"],
        "energy":   ["XOM", "CVX", "COP", "SLB"],
        "airlines": ["DAL", "UAL", "AAL", "ALK"],
    }
    etf_tickers = {"ITA": "defense", "XLE": "energy", "JETS": "airlines"}

    for date in pd.date_range("2026-01-05", periods=2):
        for sector, tkrs in tickers.items():
            for i, tkr in enumerate(tkrs):
                rows.append({
                    "date": date,
                    "ticker": tkr,
                    "sector": sector,
                    "is_etf": False,
                    "open": 100.0,
                    "high": 105.0,
                    "low": 95.0,
                    "close": 102.0,
                    "volume": 1_000_000,
                    "daily_return":   0.01 * (i + 1),
                    "return_3d":      0.02 * (i + 1),
                    "return_7d":      0.04 * (i + 1),
                    "volatility_20d": 0.01 * (i + 1),
                    "volume_ratio":   1.0 + 0.1 * i,
                    "is_trading_day": True,
                })
        # Add ETFs
        for etk, esec in etf_tickers.items():
            rows.append({
                "date": date,
                "ticker": etk,
                "sector": esec,
                "is_etf": True,
                "open": 50.0, "high": 52.0, "low": 49.0, "close": 51.0,
                "volume": 500_000,
                "daily_return": 0.01, "return_3d": 0.02, "return_7d": 0.04,
                "volatility_20d": 0.015, "volume_ratio": 1.0, "is_trading_day": True,
            })

    return pd.DataFrame(rows)


def _make_training_df() -> pd.DataFrame:
    """
    Minimal sector-level training DataFrame with fake feature columns.
    Two dates, three sectors.
    """
    rows = []
    for date in pd.date_range("2026-01-05", periods=2):
        for sector in ["defense", "energy", "airlines"]:
            row = {
                "date": date,
                "sector": sector,
                "feat_a": np.random.rand(),
                "feat_b": np.random.rand(),
                "feat_c": np.random.rand(),
            }
            rows.append(row)
    return pd.DataFrame(rows)


class _FakeEnsemble:
    """Minimal stand-in for EnsembleModel."""
    def __init__(self, sector: str, horizon: int, proba: float = 0.70):
        self.sector = sector
        self.horizon = horizon
        self.feature_cols = ["feat_a", "feat_b", "feat_c"]
        self._proba = proba

    @property
    def model_id(self) -> str:
        return f"{self.sector}_{self.horizon}d_ensemble"

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        return np.array([self._proba] * len(X))


@pytest.fixture
def market_df() -> pd.DataFrame:
    return _make_market_df()


@pytest.fixture
def training_df() -> pd.DataFrame:
    return _make_training_df()


@pytest.fixture
def ensembles() -> dict:
    return {
        "defense_7d_ensemble":  _FakeEnsemble("defense",  7, proba=0.80),
        "energy_7d_ensemble":   _FakeEnsemble("energy",   7, proba=0.55),
        "airlines_7d_ensemble": _FakeEnsemble("airlines", 7, proba=0.30),  # below threshold → DOWN
    }


# ─────────────────────────────────────────────────────────────
# _get_sector_snapshot
# ─────────────────────────────────────────────────────────────

class TestGetSectorSnapshot:
    def test_returns_correct_rows_exact_date(self, market_df):
        snap = _get_sector_snapshot("defense", "2026-01-05", market_df)
        assert not snap.empty
        assert set(snap["sector"]) == {"defense"}
        assert len(snap) == 4  # 4 non-ETF tickers

    def test_excludes_etf_tickers(self, market_df):
        snap = _get_sector_snapshot("defense", "2026-01-05", market_df)
        assert "ITA" not in snap["ticker"].values

    def test_fallback_to_prior_day(self, market_df):
        # 2026-01-07 doesn't exist — should fall back to 2026-01-06
        snap = _get_sector_snapshot("defense", "2026-01-07", market_df)
        assert not snap.empty
        assert snap["date"].iloc[0] == pd.Timestamp("2026-01-06")

    def test_returns_empty_for_missing_sector(self, market_df):
        snap = _get_sector_snapshot("semiconductors", "2026-01-05", market_df)
        assert snap.empty

    def test_returns_empty_far_future_date(self, market_df):
        snap = _get_sector_snapshot("defense", "2030-01-01", market_df)
        assert snap.empty


# ─────────────────────────────────────────────────────────────
# _score_tickers
# ─────────────────────────────────────────────────────────────

class TestScoreTickers:
    def test_returns_required_columns(self, market_df):
        snap = _get_sector_snapshot("defense", "2026-01-05", market_df)
        scored = _score_tickers(snap, weights={"momentum": 0.35, "relative": 0.30,
                                               "volume": 0.20, "stability": 0.15})
        for col in ["momentum_score", "relative_score", "volume_score",
                    "stability_score", "composite_score"]:
            assert col in scored.columns, f"Missing: {col}"

    def test_scores_in_unit_interval(self, market_df):
        snap = _get_sector_snapshot("energy", "2026-01-05", market_df)
        weights = {"momentum": 0.35, "relative": 0.30, "volume": 0.20, "stability": 0.15}
        scored = _score_tickers(snap, weights=weights)
        for col in ["momentum_score", "relative_score", "volume_score",
                    "stability_score", "composite_score"]:
            assert scored[col].between(0, 1).all(), f"{col} out of [0,1]"

    def test_empty_input_returns_empty(self):
        cols = ["ticker", "return_3d", "volatility_20d", "volume_ratio"]
        empty = pd.DataFrame(columns=cols)
        result = _score_tickers(empty, weights={"momentum": 1.0, "relative": 0,
                                                "volume": 0, "stability": 0})
        assert result.empty

    def test_higher_momentum_ranks_higher(self):
        """Ticker with highest return_3d/volatility should have momentum_score=1.0."""
        # Explicitly craft rows with different risk-adjusted momentum
        snap = pd.DataFrame({
            "ticker":        ["LMT", "RTX", "NOC", "GD"],
            "return_3d":     [0.08,  0.03,  0.01,  0.02],
            "volatility_20d":[0.01,  0.02,  0.01,  0.03],  # LMT ratio=8 is highest
            "volume_ratio":  [1.0,   1.0,   1.0,   1.0],
        })
        weights = {"momentum": 1.0, "relative": 0.0, "volume": 0.0, "stability": 0.0}
        scored = _score_tickers(snap, weights=weights).reset_index(drop=True)
        top_score = scored["momentum_score"].max()
        assert top_score == pytest.approx(1.0, abs=1e-9)

    def test_all_equal_returns_neutral(self):
        """All-equal tickers should get 0.5 score (normalised middle)."""
        equal = pd.DataFrame({
            "ticker": ["A", "B", "C"],
            "return_3d": [0.02, 0.02, 0.02],
            "volatility_20d": [0.01, 0.01, 0.01],
            "volume_ratio": [1.0, 1.0, 1.0],
        })
        weights = {"momentum": 0.25, "relative": 0.25, "volume": 0.25, "stability": 0.25}
        scored = _score_tickers(equal, weights=weights)
        assert not scored.empty
        assert (scored["momentum_score"] == 0.5).all()


# ─────────────────────────────────────────────────────────────
# rank_tickers_in_sector
# ─────────────────────────────────────────────────────────────

class TestRankTickersInSector:
    def test_returns_n_top_rows(self, market_df):
        ranked = rank_tickers_in_sector("defense", "2026-01-05", market_df, n_top=3)
        assert len(ranked) == 3

    def test_rank_column_starts_at_1(self, market_df):
        ranked = rank_tickers_in_sector("defense", "2026-01-05", market_df, n_top=4)
        assert ranked["rank"].tolist() == [1, 2, 3, 4]

    def test_sorted_descending_by_composite(self, market_df):
        ranked = rank_tickers_in_sector("defense", "2026-01-05", market_df, n_top=0)
        scores = ranked["composite_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_no_etfs_in_output(self, market_df):
        ranked = rank_tickers_in_sector("defense", "2026-01-05", market_df, n_top=10)
        assert set(ranked["ticker"]).isdisjoint(ETF_TICKERS.keys())

    def test_empty_for_unknown_sector(self, market_df):
        ranked = rank_tickers_in_sector("semiconductors", "2026-01-05", market_df)
        assert ranked.empty

    def test_empty_for_bad_date(self, market_df):
        ranked = rank_tickers_in_sector("defense", "2020-01-01", market_df)
        assert ranked.empty

    def test_required_output_columns(self, market_df):
        ranked = rank_tickers_in_sector("energy", "2026-01-05", market_df, n_top=3)
        for col in ["rank", "ticker", "sector", "composite_score"]:
            assert col in ranked.columns


# ─────────────────────────────────────────────────────────────
# generate_rankings
# ─────────────────────────────────────────────────────────────

class TestGenerateRankings:
    def test_only_up_sectors_included(self, ensembles, market_df, training_df):
        """airlines proba=0.30 < 0.52 threshold → should be excluded."""
        result = generate_rankings(ensembles, market_df, training_df,
                                   date="2026-01-05", horizon=7, min_confidence=0.52)
        if not result.empty:
            assert "airlines" not in result["sector"].values

    def test_returns_dataframe(self, ensembles, market_df, training_df):
        result = generate_rankings(ensembles, market_df, training_df,
                                   date="2026-01-05", horizon=7)
        assert isinstance(result, pd.DataFrame)

    def test_global_rank_column_present(self, ensembles, market_df, training_df):
        result = generate_rankings(ensembles, market_df, training_df,
                                   date="2026-01-05", horizon=7)
        if not result.empty:
            assert "global_rank" in result.columns

    def test_ensemble_confidence_column_present(self, ensembles, market_df, training_df):
        result = generate_rankings(ensembles, market_df, training_df,
                                   date="2026-01-05", horizon=7)
        if not result.empty:
            assert "ensemble_confidence" in result.columns
            assert result["ensemble_confidence"].between(0, 1).all()

    def test_empty_when_all_below_threshold(self, market_df, training_df):
        low_ensembles = {
            "defense_7d_ensemble":  _FakeEnsemble("defense",  7, proba=0.40),
            "energy_7d_ensemble":   _FakeEnsemble("energy",   7, proba=0.45),
        }
        result = generate_rankings(low_ensembles, market_df, training_df,
                                   date="2026-01-05", horizon=7, min_confidence=0.52)
        assert result.empty

    def test_empty_ensemble_dict(self, market_df, training_df):
        result = generate_rankings({}, market_df, training_df,
                                   date="2026-01-05", horizon=7)
        assert result.empty


# ─────────────────────────────────────────────────────────────
# format_ranking_for_llm
# ─────────────────────────────────────────────────────────────

class TestFormatRankingForLlm:
    def test_schema_keys(self, market_df, ensembles, training_df):
        ranked = generate_rankings(ensembles, market_df, training_df,
                                   date="2026-01-05", horizon=7)
        if ranked.empty:
            pytest.skip("No UP sectors in test fixture")
        rows = format_ranking_for_llm(ranked)
        required_keys = {"ticker", "sector", "rank", "composite_score",
                         "ensemble_confidence", "ensemble_direction"}
        for r in rows:
            assert required_keys.issubset(r.keys())

    def test_sector_filter(self, market_df, ensembles, training_df):
        ranked = generate_rankings(ensembles, market_df, training_df,
                                   date="2026-01-05", horizon=7)
        if ranked.empty:
            pytest.skip("No UP sectors in test fixture")
        rows = format_ranking_for_llm(ranked, sector="defense")
        assert all(r["sector"] == "defense" for r in rows)

    def test_empty_input_returns_empty_list(self):
        rows = format_ranking_for_llm(pd.DataFrame())
        assert rows == []


# ─────────────────────────────────────────────────────────────
# build_shap_top5_for_llm
# ─────────────────────────────────────────────────────────────

class TestBuildShapTop5ForLlm:
    def _sample_row(self) -> dict:
        return {
            "ticker": "LMT",
            "sector": "defense",
            "rank": 1,
            "composite_score": 0.80,
            "ensemble_confidence": 0.74,
            "ensemble_direction": "UP",
            "return_3d": 0.03,
            "return_7d": 0.05,
            "daily_return": 0.01,
            "volatility_20d": 0.015,
            "volume_ratio": 1.25,
            "momentum_score": 0.90,
            "relative_score": 0.75,
            "volume_score": 0.60,
            "stability_score": 0.80,
        }

    def test_returns_4_items(self):
        row = self._sample_row()
        result = build_shap_top5_for_llm(row)
        assert len(result) == 4

    def test_required_keys(self):
        row = self._sample_row()
        result = build_shap_top5_for_llm(row)
        for item in result:
            assert {"feature", "description", "value", "shap_value"}.issubset(item.keys())

    def test_sorted_by_shap_magnitude(self):
        row = self._sample_row()
        result = build_shap_top5_for_llm(row)
        shap_mags = [abs(item["shap_value"]) for item in result]
        assert shap_mags == sorted(shap_mags, reverse=True)

    def test_ticker_in_descriptions(self):
        row = self._sample_row()
        result = build_shap_top5_for_llm(row)
        for item in result:
            assert "LMT" in item["description"]


# ─────────────────────────────────────────────────────────────
# run_stock_ranker_backtest
# ─────────────────────────────────────────────────────────────

class TestRunStockRankerBacktest:
    def test_returns_dataframe(self, ensembles, market_df, training_df):
        bt = run_stock_ranker_backtest(
            ensembles, market_df, training_df,
            start_date="2026-01-05", end_date="2026-01-06",
            horizon=7, rebalance_freq="D",
        )
        assert isinstance(bt, pd.DataFrame)

    def test_required_columns(self, ensembles, market_df, training_df):
        bt = run_stock_ranker_backtest(
            ensembles, market_df, training_df,
            start_date="2026-01-05", end_date="2026-01-06",
            horizon=7, rebalance_freq="D",
        )
        if bt.empty:
            pytest.skip("No picks generated")
        for col in ["date", "sector", "ticker", "composite_score",
                    "forward_return", "benchmark_return", "excess_return"]:
            assert col in bt.columns

    def test_empty_backtest_for_no_up_sectors(self, market_df, training_df):
        low_ensembles = {
            "defense_7d_ensemble":  _FakeEnsemble("defense",  7, proba=0.40),
            "energy_7d_ensemble":   _FakeEnsemble("energy",   7, proba=0.40),
            "airlines_7d_ensemble": _FakeEnsemble("airlines", 7, proba=0.40),
        }
        bt = run_stock_ranker_backtest(
            low_ensembles, market_df, training_df,
            start_date="2026-01-05", end_date="2026-01-06",
            horizon=7, rebalance_freq="D",
        )
        assert bt.empty

    def test_weekly_rebalance(self, ensembles, market_df, training_df):
        bt = run_stock_ranker_backtest(
            ensembles, market_df, training_df,
            start_date="2026-01-05", end_date="2026-01-06",
            horizon=7, rebalance_freq="W",
        )
        assert isinstance(bt, pd.DataFrame)


# ─────────────────────────────────────────────────────────────
# ranker_backtest_summary
# ─────────────────────────────────────────────────────────────

class TestRankerBacktestSummary:
    def _make_bt_df(self) -> pd.DataFrame:
        records = []
        for sector in ["defense", "energy"]:
            for i in range(5):
                records.append({
                    "date": pd.Timestamp("2026-01-05"),
                    "sector": sector,
                    "ticker": f"T{i}",
                    "composite_score": 0.6,
                    "ensemble_confidence": 0.70,
                    "return_3d": 0.02,
                    "return_7d": 0.04,
                    "forward_return":   0.03 * (i + 1) * (1 if sector == "defense" else -1),
                    "benchmark_return": 0.01,
                    "excess_return":    0.02 * (i + 1) * (1 if sector == "defense" else -1),
                })
        return pd.DataFrame(records)

    def test_returns_dataframe_indexed_by_sector(self):
        bt = self._make_bt_df()
        summary = ranker_backtest_summary(bt)
        assert isinstance(summary, pd.DataFrame)
        assert set(summary.index) == {"defense", "energy"}

    def test_hit_rate_in_unit_interval(self):
        bt = self._make_bt_df()
        summary = ranker_backtest_summary(bt)
        assert summary["hit_rate"].between(0, 1).all()

    def test_sorted_by_excess_return_descending(self):
        bt = self._make_bt_df()
        summary = ranker_backtest_summary(bt)
        exc = summary["mean_excess_return"].tolist()
        assert exc == sorted(exc, reverse=True)

    def test_empty_input_returns_empty(self):
        result = ranker_backtest_summary(pd.DataFrame())
        assert result.empty


# ─────────────────────────────────────────────────────────────
# overall_ranker_summary
# ─────────────────────────────────────────────────────────────

class TestOverallRankerSummary:
    def _make_bt_df(self) -> pd.DataFrame:
        records = []
        for sector in ["defense", "energy"]:
            for i in range(5):
                records.append({
                    "date": pd.Timestamp("2026-01-05"),
                    "sector": sector,
                    "ticker": f"T{i}",
                    "composite_score": 0.6,
                    "ensemble_confidence": 0.70,
                    "return_3d": 0.02,
                    "return_7d": 0.04,
                    "forward_return":   0.02 * (i + 1),
                    "benchmark_return": 0.01,
                    "excess_return":    0.01 * (i + 1),
                })
        return pd.DataFrame(records)

    def test_required_keys(self):
        bt = self._make_bt_df()
        summary = overall_ranker_summary(bt)
        for key in ["n_picks", "n_dates", "mean_excess_return",
                    "hit_rate", "pct_positive_excess"]:
            assert key in summary

    def test_hit_rate_in_unit_interval(self):
        bt = self._make_bt_df()
        summary = overall_ranker_summary(bt)
        assert 0.0 <= summary["hit_rate"] <= 1.0

    def test_n_picks_equals_rows(self):
        bt = self._make_bt_df()
        summary = overall_ranker_summary(bt)
        assert summary["n_picks"] == len(bt)

    def test_empty_input_returns_empty_dict(self):
        result = overall_ranker_summary(pd.DataFrame())
        assert result == {}


# ─────────────────────────────────────────────────────────────
# Constants sanity checks
# ─────────────────────────────────────────────────────────────

class TestConstants:
    def test_sectors_list(self):
        assert len(SECTORS) == 5
        assert "defense" in SECTORS
        assert "semiconductors" in SECTORS

    def test_etf_tickers_mapping(self):
        assert "JETS" in ETF_TICKERS
        assert ETF_TICKERS["JETS"] == "airlines"
        assert "SOXX" in ETF_TICKERS
