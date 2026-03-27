"""
Tests for models/xgb_model.py — Session 10 advanced models.

Test philosophy:
- All tests use a small synthetic toy_df (50 days × 5 sectors = 250 rows,
  10 features) so they run fast (<10s total).
- We verify correctness of interfaces, not model accuracy.
- We do NOT run Optuna in tests (n_trials controlled via fixture).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.xgb_model import (
    select_features_shap,
    get_shap_values,
    train_xgb_direction,
    train_lgbm_direction,
    build_sector_ensemble,
    cv_ensemble_sector,
    cv_ensemble_all_sectors,
    compare_models,
    EnsembleModel,
    ScaledLogistic,
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def toy_df():
    """250-row synthetic dataset: 5 sectors × 50 days, 10 features."""
    rng = np.random.default_rng(42)
    n_days = 50
    sectors = ["airlines", "banking", "defense", "energy", "semiconductors"]
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for sector in sectors:
        for date in dates:
            row = {"date": date, "sector": sector}
            for i in range(10):
                row[f"feature_{i}"] = rng.standard_normal()
            row["target_return_3d"]   = rng.standard_normal() * 0.02
            row["target_return_7d"]   = rng.standard_normal() * 0.03
            row["target_3d_direction"] = int(row["target_return_3d"] > 0)
            row["target_7d_direction"] = int(row["target_return_7d"] > 0)
            row["sp500_daily_return"]  = rng.standard_normal() * 0.001
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def small_arrays():
    """Simple 100-sample binary classification arrays."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 10))
    y = (rng.random(100) > 0.5).astype(int)
    return X, y


# ─────────────────────────────────────────────────────────────
# SHAP Feature Selection
# ─────────────────────────────────────────────────────────────

class TestSelectFeaturesShap:

    def test_returns_list_of_strings(self, small_arrays):
        import xgboost as xgb
        X, y = small_arrays
        model = xgb.XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        model.fit(X, y)
        cols = [f"f{i}" for i in range(10)]
        result = select_features_shap(model, X, cols, k=5)
        assert isinstance(result, list)
        assert all(isinstance(c, str) for c in result)

    def test_returns_k_features(self, small_arrays):
        import xgboost as xgb
        X, y = small_arrays
        model = xgb.XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        model.fit(X, y)
        cols = [f"f{i}" for i in range(10)]
        result = select_features_shap(model, X, cols, k=6)
        assert len(result) == 6

    def test_k_capped_at_ncols(self, small_arrays):
        import xgboost as xgb
        X, y = small_arrays
        model = xgb.XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        model.fit(X, y)
        cols = [f"f{i}" for i in range(10)]
        result = select_features_shap(model, X, cols, k=100)
        assert len(result) == 10

    def test_all_names_come_from_input(self, small_arrays):
        import xgboost as xgb
        X, y = small_arrays
        model = xgb.XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        model.fit(X, y)
        cols = [f"f{i}" for i in range(10)]
        result = select_features_shap(model, X, cols, k=5)
        assert all(c in cols for c in result)

    def test_shap_values_returns_dataframe(self, small_arrays):
        import xgboost as xgb
        X, y = small_arrays
        model = xgb.XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        model.fit(X, y)
        cols = [f"f{i}" for i in range(10)]
        sv = get_shap_values(model, X[:20], cols)
        assert isinstance(sv, pd.DataFrame)
        assert sv.shape == (20, 10)
        assert list(sv.columns) == cols

    def test_lgbm_shap_works(self, small_arrays):
        import lightgbm as lgb
        X, y = small_arrays
        model = lgb.LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)
        model.fit(X, y)
        cols = [f"f{i}" for i in range(10)]
        result = select_features_shap(model, X, cols, k=4)
        assert len(result) == 4


# ─────────────────────────────────────────────────────────────
# XGBoost Direction Model
# ─────────────────────────────────────────────────────────────

class TestTrainXgbDirection:

    def test_basic_fit_predict(self, small_arrays):
        X, y = small_arrays
        model = train_xgb_direction(X[:80], y[:80], calibrate=False)
        preds = model.predict(X[80:])
        assert preds.shape == (20,)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_shape(self, small_arrays):
        X, y = small_arrays
        model = train_xgb_direction(X[:80], y[:80], calibrate=False)
        proba = model.predict_proba(X[80:])
        assert proba.shape == (20, 2)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_with_early_stopping(self, small_arrays):
        X, y = small_arrays
        model = train_xgb_direction(X[:60], y[:60], X[60:80], y[60:80], calibrate=False)
        preds = model.predict(X[80:])
        assert len(preds) == 20

    def test_calibrated_model_has_predict_proba(self, small_arrays):
        X, y = small_arrays
        model = train_xgb_direction(X[:80], y[:80], calibrate=True)
        proba = model.predict_proba(X[80:])
        # Calibrated probabilities should be in (0,1)
        assert proba[:, 1].min() >= 0.0
        assert proba[:, 1].max() <= 1.0


# ─────────────────────────────────────────────────────────────
# LightGBM Direction Model
# ─────────────────────────────────────────────────────────────

class TestTrainLgbmDirection:

    def test_basic_fit_predict(self, small_arrays):
        X, y = small_arrays
        model = train_lgbm_direction(X[:80], y[:80], calibrate=False)
        preds = model.predict(X[80:])
        assert preds.shape == (20,)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_sums_to_one(self, small_arrays):
        X, y = small_arrays
        model = train_lgbm_direction(X[:80], y[:80], calibrate=False)
        proba = model.predict_proba(X[80:])
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_with_val_set(self, small_arrays):
        X, y = small_arrays
        model = train_lgbm_direction(X[:60], y[:60], X[60:80], y[60:80], calibrate=False)
        assert model is not None


# ─────────────────────────────────────────────────────────────
# EnsembleModel
# ─────────────────────────────────────────────────────────────

class TestEnsembleModel:

    def _make_ensemble(self, small_arrays):
        """Build a minimal ensemble with mock sub-models."""
        X, y = small_arrays
        xgb_m  = train_xgb_direction(X[:80],  y[:80],  calibrate=False)
        lgbm_m = train_lgbm_direction(X[:80], y[:80], calibrate=False)

        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(X[:80])
        log_m = LogisticRegression(max_iter=200, random_state=42).fit(sc.transform(X[:80]), y[:80])

        ens = EnsembleModel(sector="airlines", horizon=3, target_col="target_3d_direction")
        ens.models = {"xgb": xgb_m, "lgbm": lgbm_m, "logistic": ScaledLogistic(sc, log_m)}
        ens.feature_cols = [f"f{i}" for i in range(10)]
        return ens, X[80:]

    def test_predict_proba_shape(self, small_arrays):
        ens, X_test = self._make_ensemble(small_arrays)
        proba = ens.predict_proba(X_test)
        assert proba.shape == (len(X_test),)

    def test_predict_binary(self, small_arrays):
        ens, X_test = self._make_ensemble(small_arrays)
        preds = ens.predict(X_test)
        assert set(preds).issubset({0, 1})

    def test_proba_in_unit_interval(self, small_arrays):
        ens, X_test = self._make_ensemble(small_arrays)
        proba = ens.predict_proba(X_test)
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_model_id(self):
        ens = EnsembleModel(sector="energy", horizon=7, target_col="target_7d_direction")
        assert ens.model_id == "energy_7d_ensemble"

    def test_repr(self):
        ens = EnsembleModel(sector="defense", horizon=3, target_col="target_3d_direction")
        assert "defense" in repr(ens)
        assert "3d" in repr(ens)

    def test_save_load(self, tmp_path, small_arrays):
        ens, _ = self._make_ensemble(small_arrays)
        path = ens.save(tmp_path)
        assert path.exists()
        loaded = EnsembleModel.load(ens.model_id, tmp_path)
        assert loaded.sector == ens.sector
        assert loaded.horizon == ens.horizon

    def test_missing_submodel_graceful(self, small_arrays):
        """Ensemble with only XGB should still predict."""
        X, y = small_arrays
        xgb_m = train_xgb_direction(X[:80], y[:80], calibrate=False)
        ens = EnsembleModel(sector="airlines", horizon=3, target_col="target_3d_direction")
        ens.models = {"xgb": xgb_m}
        ens.feature_cols = [f"f{i}" for i in range(10)]
        proba = ens.predict_proba(X[80:])
        assert proba.shape == (20,)


# ─────────────────────────────────────────────────────────────
# build_sector_ensemble (integration, no Optuna)
# ─────────────────────────────────────────────────────────────

class TestBuildSectorEnsemble:

    def test_returns_ensemble_model(self, toy_df):
        ens = build_sector_ensemble(
            toy_df, sector="airlines", horizon=3,
            train_end="2025-01-31", val_end="2025-02-15",
            top_k=5,
        )
        assert isinstance(ens, EnsembleModel)

    def test_feature_cols_populated(self, toy_df):
        ens = build_sector_ensemble(
            toy_df, sector="banking", horizon=3,
            train_end="2025-01-31", val_end="2025-02-15",
            top_k=5,
        )
        assert len(ens.feature_cols) <= 5
        assert len(ens.feature_cols) > 0

    def test_meta_contains_val_metrics(self, toy_df):
        ens = build_sector_ensemble(
            toy_df, sector="defense", horizon=3,
            train_end="2025-01-31", val_end="2025-02-15",
            top_k=5,
        )
        assert "val_accuracy" in ens.meta
        assert 0.0 <= ens.meta["val_accuracy"] <= 1.0

    def test_predict_proba_on_test(self, toy_df):
        from models.sector_model import temporal_split
        ens = build_sector_ensemble(
            toy_df, sector="energy", horizon=3,
            train_end="2025-01-31", val_end="2025-02-15",
            top_k=5,
        )
        _, _, test_df = temporal_split(toy_df, "2025-01-31", "2025-02-15")
        sec_test = test_df[test_df["sector"] == "energy"]
        if len(sec_test) > 0:
            proba = ens.predict_proba_df(sec_test)
            assert len(proba) == len(sec_test)


# ─────────────────────────────────────────────────────────────
# CV Ensemble
# ─────────────────────────────────────────────────────────────

class TestCvEnsemble:

    def test_cv_returns_dataframe(self, toy_df):
        result = cv_ensemble_sector(
            toy_df, sector="airlines", horizon=3,
            n_folds=2, min_train_days=20, top_k=5,
        )
        assert isinstance(result, pd.DataFrame)

    def test_cv_has_accuracy_column(self, toy_df):
        result = cv_ensemble_sector(
            toy_df, sector="banking", horizon=3,
            n_folds=2, min_train_days=20, top_k=5,
        )
        if len(result) > 0:
            assert "accuracy" in result.columns

    def test_cv_all_sectors_returns_dataframe(self, toy_df):
        result = cv_ensemble_all_sectors(toy_df, horizon=3, n_folds=2, top_k=5)
        assert isinstance(result, pd.DataFrame)

    def test_cv_accuracy_in_range(self, toy_df):
        result = cv_ensemble_sector(
            toy_df, sector="defense", horizon=3,
            n_folds=2, min_train_days=20, top_k=5,
        )
        if len(result) > 0:
            assert result["accuracy"].between(0.0, 1.0).all()


# ─────────────────────────────────────────────────────────────
# compare_models
# ─────────────────────────────────────────────────────────────

class TestCompareModels:

    def _make_cv_df(self, mean_acc: float, sector_list: list[str]) -> pd.DataFrame:
        rows = []
        for s in sector_list:
            for fold in range(3):
                rows.append({"sector": s, "fold": fold,
                             "accuracy": mean_acc + np.random.default_rng(fold).standard_normal() * 0.02})
        return pd.DataFrame(rows)

    def test_returns_dataframe(self):
        from models.sector_model import SECTORS
        baseline = self._make_cv_df(0.52, SECTORS)
        advanced = self._make_cv_df(0.56, SECTORS)
        result = compare_models(baseline, advanced)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(SECTORS)

    def test_has_required_columns(self):
        from models.sector_model import SECTORS
        baseline = self._make_cv_df(0.52, SECTORS)
        advanced = self._make_cv_df(0.56, SECTORS)
        result = compare_models(baseline, advanced)
        for col in ["sector", "baseline", "advanced", "delta", "improved"]:
            assert col in result.columns

    def test_improved_flag_correct(self):
        from models.sector_model import SECTORS
        baseline = self._make_cv_df(0.50, SECTORS)
        advanced = self._make_cv_df(0.58, SECTORS)
        result = compare_models(baseline, advanced)
        # All sectors improved by >0.5% → all should be ✅
        assert (result["improved"] == "✅").all()

    def test_no_improvement_flag(self):
        from models.sector_model import SECTORS
        cv = self._make_cv_df(0.52, SECTORS)
        result = compare_models(cv, cv)
        # Same CV df → delta ≈ 0 → ➡
        assert (result["improved"] == "➡").all()
