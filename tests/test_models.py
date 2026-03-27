"""
Tests for models/sector_model.py and models/evaluate.py
"""
import numpy as np
import pandas as pd
import pytest

from models.sector_model import (
    SectorModel,
    temporal_split,
    walk_forward_cv,
    summarise_cv,
    train_logistic_baseline,
    train_ridge_baseline,
    get_feature_cols,
    SECTORS,
)
from models.evaluate import (
    classification_metrics,
    regression_metrics,
    backtest,
    sector_backtest_summary,
    print_cv_summary,
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

def _make_df(n_days: int = 150, n_sectors: int = 2, seed: int = 42) -> pd.DataFrame:
    """Build a small synthetic training dataframe for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-02", periods=n_days, freq="B")  # business days
    sectors = SECTORS[:n_sectors]

    rows = []
    for sector in sectors:
        for date in dates:
            feat = {f"feat_{i}": rng.standard_normal() for i in range(10)}
            feat["date"]                   = date
            feat["sector"]                 = sector
            feat["target_3d_direction"]    = int(rng.random() > 0.5)
            feat["target_7d_direction"]    = int(rng.random() > 0.5)
            feat["target_return_3d"]       = rng.standard_normal() * 0.01
            feat["target_return_7d"]       = rng.standard_normal() * 0.015
            feat["sp500_daily_return"]     = rng.standard_normal() * 0.008
            rows.append(feat)

    return pd.DataFrame(rows)


@pytest.fixture
def df():
    return _make_df(n_days=150, n_sectors=2)


@pytest.fixture
def small_df():
    return _make_df(n_days=60, n_sectors=1)


# ─────────────────────────────────────────────────────────────
# get_feature_cols
# ─────────────────────────────────────────────────────────────

def test_get_feature_cols_excludes_meta(df):
    cols = get_feature_cols(df)
    assert "date" not in cols
    assert "sector" not in cols
    assert all(not c.startswith("target_") for c in cols)
    assert len(cols) > 0


def test_get_feature_cols_includes_features(df):
    cols = get_feature_cols(df)
    assert "feat_0" in cols
    assert "feat_9" in cols


# ─────────────────────────────────────────────────────────────
# temporal_split
# ─────────────────────────────────────────────────────────────

def test_temporal_split_sizes(df):
    # Toy fixture covers 2025-01-01 → 2025-03-01 (60 days × 5 sectors)
    train, val, test = temporal_split(df, "2025-01-31", "2025-02-15")
    assert len(train) > 0
    assert len(val) > 0
    # All three partitions together cover the full dataset (no rows lost)
    assert len(train) + len(val) + len(test) == len(df)


def test_temporal_split_no_leakage(df):
    train, val, test = temporal_split(df, "2025-07-31", "2025-10-31")
    assert train["date"].max() <= pd.Timestamp("2025-07-31")
    if len(val) > 0:
        assert val["date"].min() > pd.Timestamp("2025-07-31")
        assert val["date"].max() <= pd.Timestamp("2025-10-31")
    if len(test) > 0:
        assert test["date"].min() > pd.Timestamp("2025-10-31")


def test_temporal_split_sector_filter(df):
    train, val, test = temporal_split(df, "2025-07-31", "2025-10-31", sector="airlines")
    assert set(train["sector"].unique()) == {"airlines"}
    assert set(val["sector"].unique()) <= {"airlines"}


# ─────────────────────────────────────────────────────────────
# Baseline factories
# ─────────────────────────────────────────────────────────────

def test_logistic_baseline_fits_and_predicts():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 10))
    y = (rng.random(100) > 0.5).astype(int)
    model = train_logistic_baseline(X, y)
    preds = model.predict(X)
    assert preds.shape == (100,)
    assert set(preds).issubset({0, 1})


def test_logistic_baseline_predict_proba():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 10))
    y = (rng.random(100) > 0.5).astype(int)
    model = train_logistic_baseline(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (100,)
    assert proba.min() >= 0.0 and proba.max() <= 1.0


def test_ridge_baseline_fits_and_predicts():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((100, 10))
    y = rng.standard_normal(100) * 0.01
    model = train_ridge_baseline(X, y)
    preds = model.predict(X)
    assert preds.shape == (100,)
    assert np.isfinite(preds).all()


# ─────────────────────────────────────────────────────────────
# SectorModel
# ─────────────────────────────────────────────────────────────

def test_sector_model_target_col():
    sm = SectorModel("energy", 3, "direction")
    assert sm.target_col == "target_3d_direction"

    sm2 = SectorModel("banking", 7, "return")
    assert sm2.target_col == "target_return_7d"


def test_sector_model_model_id():
    sm = SectorModel("defense", 3, "direction")
    assert sm.model_id == "defense_3d_direction"


def test_sector_model_invalid_task():
    with pytest.raises(ValueError, match="task must be"):
        SectorModel("energy", 3, "invalid")


def test_sector_model_invalid_horizon():
    with pytest.raises(ValueError, match="horizon must be"):
        SectorModel("energy", 99, "direction")


def test_sector_model_fit_direction(df):
    sm = SectorModel("airlines", 3, "direction")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    assert sm.estimator is not None
    assert sm.train_rows > 0
    assert len(sm.feature_cols) > 0


def test_sector_model_fit_return(df):
    sm = SectorModel("airlines", 3, "return")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    preds = sm.predict(sec)
    assert preds.shape[0] == len(sec)
    assert np.isfinite(preds).all()


def test_sector_model_predict_proba_direction(df):
    sm = SectorModel("airlines", 3, "direction")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    proba = sm.predict_proba(sec)
    assert proba is not None
    assert proba.shape[0] == len(sec)
    assert np.all(proba >= 0) and np.all(proba <= 1)


def test_sector_model_predict_proba_return_is_none(df):
    sm = SectorModel("airlines", 3, "return")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    proba = sm.predict_proba(sec)
    assert proba is None


def test_sector_model_save_load(df, tmp_path):
    sm = SectorModel("airlines", 3, "direction")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    path = sm.save(directory=tmp_path)
    assert path.exists()

    loaded = SectorModel.load("airlines_3d_direction", directory=tmp_path)
    assert loaded.sector == "airlines"
    assert loaded.train_rows == sm.train_rows

    preds = loaded.predict(sec)
    assert preds.shape[0] == len(sec)


def test_sector_model_repr(df):
    sm = SectorModel("energy", 7, "return")
    assert "unfitted" in repr(sm)
    sm.fit(df[df["sector"] == "airlines"])  # fit on airlines even though named energy
    assert "fitted" in repr(sm)


# ─────────────────────────────────────────────────────────────
# classification_metrics
# ─────────────────────────────────────────────────────────────

def test_classification_metrics_perfect():
    y = np.array([0, 1, 0, 1, 1])
    m = classification_metrics(y, y, y_proba=y.astype(float))
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0


def test_classification_metrics_no_proba():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([1, 1, 0, 0])
    m = classification_metrics(y_true, y_pred)
    assert 0.0 <= m["accuracy"] <= 1.0
    assert np.isnan(m["roc_auc"])


def test_classification_metrics_with_proba():
    rng = np.random.default_rng(5)
    y_true = rng.integers(0, 2, 50)
    y_pred = y_true.copy()
    y_proba = rng.uniform(0, 1, 50)
    m = classification_metrics(y_true, y_pred, y_proba)
    assert "roc_auc" in m
    assert not np.isnan(m["roc_auc"])


# ─────────────────────────────────────────────────────────────
# regression_metrics
# ─────────────────────────────────────────────────────────────

def test_regression_metrics_perfect():
    y = np.array([0.01, -0.02, 0.005, 0.03])
    m = regression_metrics(y, y)
    assert m["mae"] < 1e-10
    assert m["rmse"] < 1e-10
    assert m["directional_accuracy"] == 1.0


def test_regression_metrics_ic_range():
    rng = np.random.default_rng(6)
    y_true = rng.standard_normal(50)
    y_pred = y_true + rng.standard_normal(50) * 0.1
    m = regression_metrics(y_true, y_pred)
    assert -1.0 <= m["ic"] <= 1.0
    assert m["ic"] > 0.5  # strong correlation expected


def test_regression_metrics_short_series():
    m = regression_metrics(np.array([0.01]), np.array([0.02]))
    assert np.isnan(m["mae"])


# ─────────────────────────────────────────────────────────────
# walk_forward_cv
# ─────────────────────────────────────────────────────────────

def test_walk_forward_cv_returns_folds(df):
    folds = walk_forward_cv(
        df=df,
        sector="airlines",
        target_col="target_3d_direction",
        model_fn=train_logistic_baseline,
        n_folds=3,
        min_train_days=40,
        fold_size_days=20,
    )
    assert len(folds) == 3
    for f in folds:
        assert "accuracy" in f.metrics
        assert f.train_rows > 0
        assert f.val_rows > 0


def test_walk_forward_cv_no_leakage(df):
    """Training end must be before validation start in every fold."""
    folds = walk_forward_cv(
        df=df,
        sector="airlines",
        target_col="target_3d_direction",
        model_fn=train_logistic_baseline,
        n_folds=3,
        min_train_days=40,
        fold_size_days=20,
    )
    for f in folds:
        assert f.train_end < f.val_start


def test_walk_forward_cv_expanding_window(df):
    """Each fold should have more or equal training rows than the previous."""
    folds = walk_forward_cv(
        df=df,
        sector="airlines",
        target_col="target_3d_direction",
        model_fn=train_logistic_baseline,
        n_folds=3,
        min_train_days=40,
        fold_size_days=20,
    )
    for i in range(1, len(folds)):
        assert folds[i].train_rows >= folds[i - 1].train_rows


def test_walk_forward_cv_too_few_rows():
    tiny_df = _make_df(n_days=20, n_sectors=1)
    with pytest.raises(ValueError, match="only"):
        walk_forward_cv(
            df=tiny_df,
            sector="airlines",
            target_col="target_3d_direction",
            model_fn=train_logistic_baseline,
            n_folds=5,
            min_train_days=90,
        )


# ─────────────────────────────────────────────────────────────
# summarise_cv
# ─────────────────────────────────────────────────────────────

def test_summarise_cv_shape(df):
    folds = walk_forward_cv(
        df=df,
        sector="airlines",
        target_col="target_3d_direction",
        model_fn=train_logistic_baseline,
        n_folds=3,
        min_train_days=40,
        fold_size_days=20,
    )
    summary = summarise_cv(folds)
    assert len(summary) == 3
    assert "accuracy" in summary.columns
    assert "sector" in summary.columns


# ─────────────────────────────────────────────────────────────
# backtest
# ─────────────────────────────────────────────────────────────

def test_backtest_runs(df):
    sm = SectorModel("airlines", 3, "direction")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    models = {"airlines_3d_direction": sm}
    bt = backtest(df[df["sector"] == "airlines"], models, horizon=3)
    assert len(bt) > 0
    assert "strategy_return" in bt.columns
    assert "cumulative_strategy" in bt.columns


def test_backtest_cumulative_starts_near_one(df):
    sm = SectorModel("airlines", 3, "direction")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    bt = backtest(sec, {"airlines_3d_direction": sm}, horizon=3)
    first = bt.sort_values("date")["cumulative_strategy"].iloc[0]
    assert 0.8 <= first <= 1.2  # first value close to 1.0


def test_backtest_empty_without_model(df):
    bt = backtest(df, models={}, horizon=3)
    assert bt.empty


def test_sector_backtest_summary_columns(df):
    sm = SectorModel("airlines", 3, "direction")
    sec = df[df["sector"] == "airlines"].copy()
    sm.fit(sec)
    bt = backtest(sec, {"airlines_3d_direction": sm}, horizon=3)
    summary = sector_backtest_summary(bt)
    assert "sharpe" in summary.columns
    assert "hit_rate_pct" in summary.columns
    assert "max_drawdown_pct" in summary.columns
    assert "total_return_pct" in summary.columns


# ─────────────────────────────────────────────────────────────
# print_cv_summary (smoke test)
# ─────────────────────────────────────────────────────────────

def test_print_cv_summary_smoke(df, capsys):
    folds = walk_forward_cv(
        df=df,
        sector="airlines",
        target_col="target_3d_direction",
        model_fn=train_logistic_baseline,
        n_folds=2,
        min_train_days=40,
        fold_size_days=20,
    )
    summary = summarise_cv(folds)
    print_cv_summary(summary)
    captured = capsys.readouterr()
    assert "airlines" in captured.out


def test_print_cv_summary_empty(capsys):
    print_cv_summary(pd.DataFrame())
    captured = capsys.readouterr()
    assert "no CV results" in captured.out
