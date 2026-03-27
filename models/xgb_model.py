"""
GEOSTOCKS — XGBoost / LightGBM Models with Optuna Tuning
==========================================================
Session 10: upgrade from Logistic/Ridge baselines to gradient-boosted trees.

KEY DESIGN DECISIONS (driven by data constraints)
--------------------------------------------------
Problem: 303 training rows × 263 features per sector = 1.15x ratio.
         This is the hardest regime for tree models — must fight hard overfitting.

Mitigations applied:
  1. SHAP-based feature selection (top-K per sector, tuned)
     - Reduces features before hyperparameter search
     - Each sector gets its OWN feature set (sector-routed signals matter differently)

  2. Aggressive tree depth + leaf constraints
     - max_depth ≤ 4 (XGBoost), num_leaves ≤ 15 (LightGBM)
     - min_child_weight / min_data_in_leaf = 20–40

  3. Strong subsampling
     - subsample / bagging_fraction = 0.6–0.8
     - colsample_bytree / feature_fraction = 0.3–0.5

  4. Early stopping on validation fold (no Optuna needed for this)
     - Prevents fitting to noise on small datasets

  5. Optuna with Bayesian search over the regularisation budget
     - Objective: maximise mean CV ROC-AUC across walk-forward folds
     - 30 trials per (sector, horizon) — fast on 300-row datasets

  6. Calibration (Platt scaling) on direction models
     - Raw XGB probabilities are over-confident on small data
     - CalibratedClassifierCV(cv=3) applied post-fit

  7. Ensemble: simple average of XGBoost + LightGBM + Logistic
     - Diversity reduces variance without needing more data

Public API
----------
    select_features_shap(model, X, feature_cols, k)       → list[str]
    train_xgb_direction(X_train, y_train, X_val, y_val)   → fitted model
    train_lgbm_direction(X_train, y_train, X_val, y_val)  → fitted model
    tune_xgb_with_optuna(df, sector, target_col, n_trials) → best_params dict
    build_sector_ensemble(df, sector, horizon, save_dir)   → EnsembleModel
    train_all_advanced(df, train_end, val_end, save_dir)   → dict[id, model]
    compare_models(baseline_cv, advanced_cv)               → pd.DataFrame
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config.settings import MODELS_DIR
from models.evaluate import classification_metrics
from models.sector_model import (
    get_feature_cols,
    temporal_split,
    SECTORS,
    HORIZONS,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

# How many SHAP-selected features per sector (tuned via Optuna range 20–60)
DEFAULT_TOP_K_FEATURES = 40

# Minimum samples per leaf — the single most important overfitting guard
MIN_SAMPLES_LEAF = 20

# Early-stopping rounds for XGB/LGB
EARLY_STOPPING_ROUNDS = 30

# Optuna: trials per (sector, horizon) pair
OPTUNA_N_TRIALS = 40

# CV folds used inside Optuna objective
OPTUNA_N_FOLDS = 4
OPTUNA_MIN_TRAIN_DAYS = 150


# ─────────────────────────────────────────────────────────────
# 1. Feature Selection via SHAP
# ─────────────────────────────────────────────────────────────

def select_features_shap(
    model: Any,
    X_train: np.ndarray,
    feature_cols: list[str],
    k: int = DEFAULT_TOP_K_FEATURES,
) -> list[str]:
    """
    Fit a SHAP TreeExplainer on the trained model and return the top-k
    feature column names by mean absolute SHAP value.

    Works with XGBoost, LightGBM, and sklearn tree-based estimators.
    Falls back to permutation importance if SHAP fails.

    Parameters
    ----------
    model        : fitted tree model (XGBClassifier / LGBMClassifier)
    X_train      : training feature matrix used to fit the model
    feature_cols : list of feature names (len == X_train.shape[1])
    k            : number of top features to return

    Returns
    -------
    list[str]  — top-k feature names, ordered by importance descending
    """
    k = min(k, len(feature_cols))
    try:
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        # Use a sample for speed on large feature sets
        sample = X_train if len(X_train) <= 200 else X_train[
            np.random.default_rng(42).choice(len(X_train), 200, replace=False)
        ]
        shap_values = explainer.shap_values(sample)
        # For binary classifiers LightGBM may return list; take class-1
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        importances = np.abs(shap_values).mean(axis=0)
    except Exception:
        # Fallback: use native feature_importances_
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            return feature_cols[:k]

    top_idx = np.argsort(importances)[::-1][:k]
    return [feature_cols[i] for i in top_idx]


def get_shap_values(
    model: Any,
    X: np.ndarray,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Return a DataFrame of SHAP values (rows = samples, cols = feature names).
    Used for LLM explanation wiring in Session 10.
    """
    try:
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        return pd.DataFrame(sv, columns=feature_cols)
    except Exception:
        return pd.DataFrame(np.zeros((len(X), len(feature_cols))), columns=feature_cols)


# ─────────────────────────────────────────────────────────────
# 2. XGBoost Classifier (Direction)
# ─────────────────────────────────────────────────────────────

def _xgb_params(overrides: dict | None = None) -> dict:
    """Default XGBoost params tuned for small datasets (300 rows, 40 features)."""
    base = {
        "objective":           "binary:logistic",
        "eval_metric":         "auc",
        "max_depth":           3,
        "n_estimators":        500,
        "learning_rate":       0.03,
        "min_child_weight":    20,
        "subsample":           0.7,
        "colsample_bytree":    0.4,
        "colsample_bylevel":   0.7,
        "reg_alpha":           0.5,     # L1
        "reg_lambda":          2.0,     # L2
        "gamma":               0.1,     # min loss reduction to split
        "scale_pos_weight":    1.0,     # set dynamically for imbalance
        "random_state":        42,
        "verbosity":           0,
        "n_jobs":              -1,
    }
    if overrides:
        base.update(overrides)
    return base


def train_xgb_direction(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray | None = None,
    y_val:   np.ndarray | None = None,
    params:  dict | None = None,
    calibrate: bool = True,
) -> Any:
    """
    Train an XGBClassifier for binary direction prediction.

    Early stopping is applied if X_val / y_val are provided.
    Platt calibration is applied post-fit when calibrate=True.

    Returns a fitted model with .predict() and .predict_proba() methods.
    """
    pos = y_train.sum()
    neg = len(y_train) - pos
    spw = float(neg / pos) if pos > 0 else 1.0

    p = _xgb_params(params)
    p["scale_pos_weight"] = spw

    if X_val is not None and y_val is not None and len(X_val) >= 5:
        # XGBoost 3.x: early_stopping_rounds belongs in the constructor
        p["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS
        model = xgb.XGBClassifier(**p)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        model = xgb.XGBClassifier(**p)
        model.fit(X_train, y_train, verbose=False)

    if calibrate and len(X_train) >= 30:
        # CalibratedClassifierCV refits XGB without eval_set — must strip early_stopping_rounds
        p_cal = {k: v for k, v in p.items() if k != "early_stopping_rounds"}
        p_cal.pop("scale_pos_weight", None)
        cal_base = xgb.XGBClassifier(**p_cal)
        model = CalibratedClassifierCV(cal_base, method="sigmoid", cv=3)
        model.fit(X_train, y_train)

    return model


# ─────────────────────────────────────────────────────────────
# 3. LightGBM Classifier (Direction)
# ─────────────────────────────────────────────────────────────

def _lgbm_params(overrides: dict | None = None) -> dict:
    """Default LightGBM params tuned for small datasets."""
    base = {
        "objective":          "binary",
        "metric":             "auc",
        "num_leaves":         15,
        "max_depth":          4,
        "n_estimators":       500,
        "learning_rate":      0.03,
        "min_data_in_leaf":   20,
        "feature_fraction":   0.4,
        "bagging_fraction":   0.7,
        "bagging_freq":       5,
        "reg_alpha":          0.5,
        "reg_lambda":         2.0,
        "min_gain_to_split":  0.1,
        "is_unbalance":       True,
        "random_state":       42,
        "verbosity":          -1,
        "n_jobs":             -1,
    }
    if overrides:
        base.update(overrides)
    return base


def train_lgbm_direction(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray | None = None,
    y_val:   np.ndarray | None = None,
    params:  dict | None = None,
    calibrate: bool = True,
) -> Any:
    """
    Train an LGBMClassifier for binary direction prediction.
    Early stopping + optional Platt calibration.
    """
    p = _lgbm_params(params)

    model = lgb.LGBMClassifier(**p)

    callbacks = [lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                 lgb.log_evaluation(-1)]

    if X_val is not None and y_val is not None and len(X_val) >= 5:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )
    else:
        model.fit(X_train, y_train)

    if calibrate and len(X_train) >= 30:
        model = CalibratedClassifierCV(model, method="sigmoid", cv=3)
        model.fit(X_train, y_train)

    return model


# ─────────────────────────────────────────────────────────────
# 4. Optuna Hyperparameter Tuning
# ─────────────────────────────────────────────────────────────

def _make_optuna_objective(
    df: pd.DataFrame,
    sector: str,
    target_col: str,
    model_type: str = "xgb",
) -> Any:
    """
    Return an Optuna objective function that:
      1. Samples hyperparameters
      2. Selects SHAP top-k features on training data
      3. Runs walk-forward CV (OPTUNA_N_FOLDS folds)
      4. Returns mean ROC-AUC across folds

    The objective maximises ROC-AUC (Optuna direction="maximize").
    """
    from models.evaluate import classification_metrics as cls_metrics

    def objective(trial: optuna.Trial) -> float:
        k = trial.suggest_int("top_k_features", 20, 60)
        lr = trial.suggest_float("learning_rate", 0.01, 0.1, log=True)
        n_est = trial.suggest_int("n_estimators", 100, 600)
        reg_alpha = trial.suggest_float("reg_alpha", 0.01, 5.0, log=True)
        reg_lambda = trial.suggest_float("reg_lambda", 0.1, 10.0, log=True)
        subsample = trial.suggest_float("subsample", 0.5, 0.9)
        col_frac = trial.suggest_float("col_frac", 0.25, 0.6)

        if model_type == "xgb":
            max_depth = trial.suggest_int("max_depth", 2, 5)
            min_cw = trial.suggest_int("min_child_weight", 10, 50)
        else:
            num_leaves = trial.suggest_int("num_leaves", 8, 31)
            min_leaf = trial.suggest_int("min_data_in_leaf", 10, 50)

        auc_scores = []

        # Walk-forward CV inside Optuna — uses OPTUNA_N_FOLDS
        sec_df = df[df["sector"] == sector].sort_values("date").reset_index(drop=True)
        all_feature_cols = get_feature_cols(sec_df)
        n = len(sec_df)
        fold_size = max(30, (n - OPTUNA_MIN_TRAIN_DAYS) // OPTUNA_N_FOLDS)
        first_cutoff = OPTUNA_MIN_TRAIN_DAYS

        for i in range(OPTUNA_N_FOLDS):
            train_end_idx = first_cutoff + i * fold_size - 1
            val_end_idx   = min(train_end_idx + fold_size, n - 1)
            val_start_idx = train_end_idx + 1

            if val_start_idx >= n:
                break

            tr = sec_df.iloc[: train_end_idx + 1]
            vl = sec_df.iloc[val_start_idx : val_end_idx + 1]

            X_tr = tr[all_feature_cols].values.astype(float)
            y_tr = tr[target_col].values
            X_vl = vl[all_feature_cols].values.astype(float)
            y_vl = vl[target_col].values

            # Drop NaN rows
            tm = ~np.isnan(X_tr).any(axis=1) & ~np.isnan(y_tr)
            vm = ~np.isnan(X_vl).any(axis=1) & ~np.isnan(y_vl)
            X_tr, y_tr = X_tr[tm], y_tr[tm]
            X_vl, y_vl = X_vl[vm], y_vl[vm]

            if len(X_tr) < 30 or len(X_vl) < 5:
                continue

            # Fit a quick un-calibrated model to get SHAP features
            if model_type == "xgb":
                _p = {"max_depth": max_depth, "min_child_weight": min_cw,
                      "learning_rate": lr, "n_estimators": min(n_est, 200),
                      "subsample": subsample, "colsample_bytree": col_frac,
                      "reg_alpha": reg_alpha, "reg_lambda": reg_lambda,
                      "objective": "binary:logistic", "random_state": 42,
                      "verbosity": 0, "n_jobs": -1}
                _m = xgb.XGBClassifier(**_p)
            else:
                _p = {"num_leaves": num_leaves, "min_data_in_leaf": min_leaf,
                      "learning_rate": lr, "n_estimators": min(n_est, 200),
                      "feature_fraction": col_frac, "bagging_fraction": subsample,
                      "bagging_freq": 5, "reg_alpha": reg_alpha, "reg_lambda": reg_lambda,
                      "objective": "binary", "random_state": 42, "verbosity": -1}
                _m = lgb.LGBMClassifier(**_p)

            _m.fit(X_tr, y_tr)

            # SHAP feature selection
            top_feats = select_features_shap(_m, X_tr, all_feature_cols, k=k)
            feat_idx  = [all_feature_cols.index(f) for f in top_feats]
            X_tr_s = X_tr[:, feat_idx]
            X_vl_s = X_vl[:, feat_idx]

            # Full model with early stopping
            if model_type == "xgb":
                _p["n_estimators"] = n_est
                _p["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS  # XGBoost 3.x: in constructor
                m = xgb.XGBClassifier(**_p)
                m.fit(X_tr_s, y_tr, eval_set=[(X_vl_s, y_vl)], verbose=False)
            else:
                _p["n_estimators"] = n_est
                m = lgb.LGBMClassifier(**_p)
                m.fit(X_tr_s, y_tr, eval_set=[(X_vl_s, y_vl)],
                      callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                                 lgb.log_evaluation(-1)])

            proba = m.predict_proba(X_vl_s)[:, 1]
            pred  = (proba >= 0.5).astype(int)
            metrics = cls_metrics(y_vl, pred, proba)
            auc = metrics.get("roc_auc", 0.5)
            auc_scores.append(auc)

        return float(np.mean(auc_scores)) if auc_scores else 0.5

    return objective


def tune_with_optuna(
    df: pd.DataFrame,
    sector: str,
    target_col: str,
    model_type: str = "xgb",
    n_trials: int = OPTUNA_N_TRIALS,
) -> dict:
    """
    Run Optuna Bayesian search for one (sector, target_col, model_type).

    Returns the best hyperparameter dict from the study.
    Prints a one-line summary: best AUC + best params.
    """
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(
        _make_optuna_objective(df, sector, target_col, model_type),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    best = study.best_params
    print(f"  [{model_type.upper()}] {sector:20s} {target_col}: "
          f"best AUC={study.best_value:.4f}  "
          f"top_k={best.get('top_k_features', DEFAULT_TOP_K_FEATURES)}")
    return best


# ─────────────────────────────────────────────────────────────
# 5. Ensemble Model
# ─────────────────────────────────────────────────────────────

class ScaledLogistic:
    """
    Picklable wrapper: StandardScaler → LogisticRegression.
    Defined at module level so pickle can resolve it.
    """
    def __init__(self, scaler: StandardScaler, logistic: LogisticRegression) -> None:
        self._sc = scaler
        self._lg = logistic

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._lg.predict_proba(self._sc.transform(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._lg.predict(self._sc.transform(X))


class EnsembleModel:
    """
    Soft-voting ensemble of XGBoost + LightGBM + Logistic Regression.

    Given the small dataset size, averaging three diverse models reduces
    variance without requiring additional data.

    Attributes
    ----------
    sector, horizon, target_col : str / int / str
    models       : dict name → fitted model
    feature_cols : list[str]  — SHAP-selected feature set (shared)
    weights      : dict name → float  — contribution to ensemble
    cv_summary   : pd.DataFrame | None
    meta         : dict — stores training stats
    """

    def __init__(
        self,
        sector: str,
        horizon: int,
        target_col: str,
        weights: dict | None = None,
    ) -> None:
        self.sector     = sector
        self.horizon    = horizon
        self.target_col = target_col
        self.models:       dict[str, Any] = {}
        self.feature_cols: list[str] = []
        self.weights    = weights or {"xgb": 0.4, "lgbm": 0.4, "logistic": 0.2}
        self.cv_summary: pd.DataFrame | None = None
        self.meta:       dict = {}

    @property
    def model_id(self) -> str:
        return f"{self.sector}_{self.horizon}d_ensemble"

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Weighted average of class-1 probabilities from all sub-models."""
        proba = np.zeros(len(X))
        total_w = 0.0
        for name, w in self.weights.items():
            if name not in self.models:
                continue
            m = self.models[name]
            if hasattr(m, "predict_proba"):
                proba += w * m.predict_proba(X)[:, 1]
            else:
                proba += w * m.predict(X).astype(float)
            total_w += w
        return proba / total_w if total_w > 0 else proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary prediction: up (1) if ensemble proba >= 0.5."""
        return (self.predict_proba(X) >= 0.5).astype(int)

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Convenience: accepts DataFrame, selects feature_cols."""
        return self.predict_proba(df[self.feature_cols].values)

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba_df(df) >= 0.5).astype(int)

    def save(self, directory: Path | None = None) -> Path:
        out_dir = Path(directory or MODELS_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.model_id}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, model_id: str, directory: Path | None = None) -> "EnsembleModel":
        out_dir = Path(directory or MODELS_DIR)
        path = out_dir / f"{model_id}.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)

    def __repr__(self) -> str:
        sub = list(self.models.keys())
        return (f"EnsembleModel({self.sector!r}, {self.horizon}d, {self.target_col!r}) "
                f"[{sub}, {len(self.feature_cols)} features]")


# ─────────────────────────────────────────────────────────────
# 6. Build Sector Ensemble (full pipeline)
# ─────────────────────────────────────────────────────────────

def build_sector_ensemble(
    df: pd.DataFrame,
    sector: str,
    horizon: int,
    train_end: str,
    val_end:   str,
    best_params_xgb:  dict | None = None,
    best_params_lgbm: dict | None = None,
    top_k: int = DEFAULT_TOP_K_FEATURES,
    save_dir: Path | None = None,
) -> EnsembleModel:
    """
    Full pipeline for one (sector, horizon) ensemble:

    Step 1 — Temporal split (train / val / test)
    Step 2 — Initial XGB fit on train → SHAP feature selection (top-k)
    Step 3 — Refit XGB + LightGBM + Logistic on selected features with val early-stop
    Step 4 — Calibrate probabilities
    Step 5 — Compute val-set metrics (stored in ensemble.meta)
    Step 6 — Optionally save model

    Parameters
    ----------
    df               : full training dataset
    sector           : one of SECTORS
    horizon          : 3 or 7
    train_end        : cutoff date for training (e.g. "2025-10-31")
    val_end          : cutoff date for validation (e.g. "2025-12-31")
    best_params_xgb  : Optuna best params for XGB (optional)
    best_params_lgbm : Optuna best params for LGBM (optional)
    top_k            : number of SHAP features to select
    save_dir         : where to save the ensemble .pkl

    Returns
    -------
    EnsembleModel with .models, .feature_cols, .meta populated
    """
    target_col = f"target_{horizon}d_direction"

    # ── 1. Split ──────────────────────────────────────────────
    train_df, val_df, test_df = temporal_split(df, train_end, val_end)
    sec_train = train_df[train_df["sector"] == sector].copy()
    sec_val   = val_df[val_df["sector"] == sector].copy()

    all_feature_cols = get_feature_cols(df)

    X_tr = sec_train[all_feature_cols].values.astype(float)
    y_tr = sec_train[target_col].values
    X_vl = sec_val[all_feature_cols].values.astype(float) if len(sec_val) > 0 else None
    y_vl = sec_val[target_col].values if len(sec_val) > 0 else None

    # Drop NaN rows
    tr_mask = ~np.isnan(X_tr).any(axis=1) & ~np.isnan(y_tr)
    X_tr, y_tr = X_tr[tr_mask], y_tr[tr_mask]
    if X_vl is not None:
        vl_mask = ~np.isnan(X_vl).any(axis=1) & ~np.isnan(y_vl)
        X_vl, y_vl = X_vl[vl_mask], y_vl[vl_mask]

    print(f"  [{sector:15s} {horizon}d] train={len(X_tr)}, val={len(X_vl) if X_vl is not None else 0}")

    if len(X_tr) < 30:
        raise ValueError(f"Not enough training rows for {sector} {horizon}d: {len(X_tr)}")

    # ── 2. SHAP feature selection on quick XGB ────────────────
    _xgb_quick = xgb.XGBClassifier(
        **_xgb_params({"n_estimators": 150, "learning_rate": 0.05})
    )
    _xgb_quick.fit(X_tr, y_tr, verbose=False)
    top_feature_cols = select_features_shap(_xgb_quick, X_tr, all_feature_cols, k=top_k)

    feat_idx  = [all_feature_cols.index(f) for f in top_feature_cols]
    X_tr_s    = X_tr[:, feat_idx]
    X_vl_s    = X_vl[:, feat_idx] if X_vl is not None else None

    # ── 3. Fit XGB, LightGBM, Logistic on selected features ──
    xgb_params  = {}
    lgbm_params = {}

    # Map Optuna params back to model params
    if best_params_xgb:
        xgb_params = {
            "learning_rate":    best_params_xgb.get("learning_rate", 0.03),
            "n_estimators":     best_params_xgb.get("n_estimators", 400),
            "max_depth":        best_params_xgb.get("max_depth", 3),
            "min_child_weight": best_params_xgb.get("min_child_weight", 20),
            "subsample":        best_params_xgb.get("subsample", 0.7),
            "colsample_bytree": best_params_xgb.get("col_frac", 0.4),
            "reg_alpha":        best_params_xgb.get("reg_alpha", 0.5),
            "reg_lambda":       best_params_xgb.get("reg_lambda", 2.0),
        }
    if best_params_lgbm:
        lgbm_params = {
            "learning_rate":  best_params_lgbm.get("learning_rate", 0.03),
            "n_estimators":   best_params_lgbm.get("n_estimators", 400),
            "num_leaves":     best_params_lgbm.get("num_leaves", 15),
            "min_data_in_leaf": best_params_lgbm.get("min_data_in_leaf", 20),
            "feature_fraction": best_params_lgbm.get("col_frac", 0.4),
            "bagging_fraction": best_params_lgbm.get("subsample", 0.7),
            "reg_alpha":      best_params_lgbm.get("reg_alpha", 0.5),
            "reg_lambda":     best_params_lgbm.get("reg_lambda", 2.0),
        }

    xgb_model  = train_xgb_direction(X_tr_s, y_tr, X_vl_s, y_vl, params=xgb_params, calibrate=True)
    lgbm_model = train_lgbm_direction(X_tr_s, y_tr, X_vl_s, y_vl, params=lgbm_params, calibrate=True)

    # Logistic on scaled features — wrapped in picklable ScaledLogistic
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_s)
    logistic = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
    logistic.fit(X_tr_scaled, y_tr)
    logistic_wrapped = ScaledLogistic(scaler, logistic)

    # ── 4. Assemble ensemble ──────────────────────────────────
    ensemble = EnsembleModel(sector=sector, horizon=horizon, target_col=target_col)
    ensemble.models = {"xgb": xgb_model, "lgbm": lgbm_model, "logistic": logistic_wrapped}
    ensemble.feature_cols = top_feature_cols

    # ── 5. Validation metrics ─────────────────────────────────
    if X_vl_s is not None and len(X_vl_s) > 0:
        proba_val = ensemble.predict_proba(X_vl_s)
        pred_val  = (proba_val >= 0.5).astype(int)
        val_metrics = classification_metrics(y_vl, pred_val, proba_val)
        ensemble.meta = {
            "train_rows":       len(X_tr),
            "val_rows":         len(X_vl_s),
            "val_accuracy":     val_metrics.get("accuracy", 0),
            "val_roc_auc":      val_metrics.get("roc_auc", 0),
            "val_f1":           val_metrics.get("f1", 0),
            "n_features":       len(top_feature_cols),
            "top_features":     top_feature_cols[:10],
        }
        print(f"    val accuracy={val_metrics['accuracy']:.4f}  "
              f"auc={val_metrics.get('roc_auc', 0):.4f}  "
              f"features={len(top_feature_cols)}")
    else:
        ensemble.meta = {"train_rows": len(X_tr), "n_features": len(top_feature_cols)}

    # ── 6. Save ───────────────────────────────────────────────
    if save_dir is not None:
        ensemble.save(Path(save_dir))

    return ensemble


# ─────────────────────────────────────────────────────────────
# 7. Train All Advanced Models
# ─────────────────────────────────────────────────────────────

def train_all_advanced(
    df: pd.DataFrame,
    train_end:  str = "2025-10-31",
    val_end:    str = "2025-12-31",
    horizons:   list[int] | None = None,
    run_optuna: bool = True,
    n_trials:   int = OPTUNA_N_TRIALS,
    top_k:      int = DEFAULT_TOP_K_FEATURES,
    save_dir:   Path | None = None,
) -> dict[str, EnsembleModel]:
    """
    Train EnsembleModel for every (sector, horizon) combination.

    When run_optuna=True, runs Bayesian hyperparameter search before
    building each ensemble. This takes ~5–10 min for 5 sectors × 2 horizons.
    When run_optuna=False, uses well-tuned defaults (fast, ~30s total).

    Returns
    -------
    dict mapping "{sector}_{horizon}d_ensemble" → EnsembleModel
    """
    if horizons is None:
        horizons = HORIZONS  # [3, 7] — skip 1d (imbalanced) and 5d (redundant)

    results: dict[str, EnsembleModel] = {}

    for sector in SECTORS:
        for horizon in horizons:
            target_col = f"target_{horizon}d_direction"
            print(f"\n{'─'*60}")
            print(f"  Building: {sector} | {horizon}d direction")
            print(f"{'─'*60}")

            best_xgb  = None
            best_lgbm = None

            if run_optuna:
                print("  Optuna XGB tuning ...")
                best_xgb  = tune_with_optuna(df, sector, target_col, "xgb",  n_trials)
                print("  Optuna LGBM tuning ...")
                best_lgbm = tune_with_optuna(df, sector, target_col, "lgbm", n_trials)

            try:
                ensemble = build_sector_ensemble(
                    df=df, sector=sector, horizon=horizon,
                    train_end=train_end, val_end=val_end,
                    best_params_xgb=best_xgb,
                    best_params_lgbm=best_lgbm,
                    top_k=best_xgb.get("top_k_features", top_k) if best_xgb else top_k,
                    save_dir=save_dir,
                )
                results[ensemble.model_id] = ensemble
            except ValueError as e:
                print(f"  ⚠ Skipped: {e}")

    return results


# ─────────────────────────────────────────────────────────────
# 8. Model Comparison Utility
# ─────────────────────────────────────────────────────────────

def compare_models(
    baseline_cv: pd.DataFrame,
    advanced_cv: pd.DataFrame,
    metric: str = "accuracy",
) -> pd.DataFrame:
    """
    Compare mean CV metric between baseline and advanced models.

    Parameters
    ----------
    baseline_cv  : summarise_cv() output from Session 9 baselines
    advanced_cv  : summarise_cv() output from Session 10 advanced models
    metric       : column to compare (default "accuracy")

    Returns
    -------
    pd.DataFrame with columns: sector, baseline, advanced, delta, improved
    """
    rows = []
    for sector in SECTORS:
        b = baseline_cv[baseline_cv["sector"] == sector][metric].mean()
        a = advanced_cv[advanced_cv["sector"] == sector][metric].mean() if len(
            advanced_cv[advanced_cv["sector"] == sector]) > 0 else float("nan")
        delta = a - b if not (np.isnan(a) or np.isnan(b)) else float("nan")
        rows.append({
            "sector":   sector,
            "baseline": round(b, 4),
            "advanced": round(a, 4) if not np.isnan(a) else "—",
            "delta":    f"+{delta:.4f}" if not np.isnan(delta) and delta >= 0
                        else (f"{delta:.4f}" if not np.isnan(delta) else "—"),
            "improved": "✅" if not np.isnan(delta) and delta > 0.005 else (
                        "➡" if not np.isnan(delta) and abs(delta) <= 0.005 else "⚠️"),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 9. Walk-Forward CV with Ensemble (for fair comparison)
# ─────────────────────────────────────────────────────────────

def cv_ensemble_sector(
    df: pd.DataFrame,
    sector: str,
    horizon: int,
    n_folds: int = 5,
    min_train_days: int = 150,
    top_k: int = DEFAULT_TOP_K_FEATURES,
) -> pd.DataFrame:
    """
    Walk-forward CV for a single sector's ensemble model.
    Matches the CV protocol used in Session 9 baselines for fair comparison.

    Each fold:
      1. SHAP feature selection on training slice
      2. XGB + LGBM + Logistic trained on training slice
      3. Ensemble evaluated on validation slice

    Returns summarise_cv()-compatible DataFrame.
    """
    from models.evaluate import classification_metrics as cls_metrics

    target_col = f"target_{horizon}d_direction"
    sec_df = df[df["sector"] == sector].sort_values("date").reset_index(drop=True)
    all_feature_cols = get_feature_cols(sec_df)
    n = len(sec_df)

    fold_size    = max(30, (n - min_train_days) // n_folds)
    first_cutoff = min_train_days

    records = []
    for i in range(n_folds):
        train_end_idx = first_cutoff + i * fold_size - 1
        val_start_idx = train_end_idx + 1
        val_end_idx   = min(val_start_idx + fold_size - 1, n - 1)

        if val_start_idx >= n:
            break

        tr = sec_df.iloc[: train_end_idx + 1]
        vl = sec_df.iloc[val_start_idx : val_end_idx + 1]

        X_tr = tr[all_feature_cols].values.astype(float)
        y_tr = tr[target_col].values
        X_vl = vl[all_feature_cols].values.astype(float)
        y_vl = vl[target_col].values

        tm = ~np.isnan(X_tr).any(axis=1) & ~np.isnan(y_tr)
        vm = ~np.isnan(X_vl).any(axis=1) & ~np.isnan(y_vl)
        X_tr, y_tr = X_tr[tm], y_tr[tm]
        X_vl, y_vl = X_vl[vm], y_vl[vm]

        if len(X_tr) < 30 or len(X_vl) < 5:
            continue

        # SHAP feature selection
        _quick = xgb.XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            random_state=42, verbosity=0, n_jobs=-1
        )
        _quick.fit(X_tr, y_tr)
        top_feats = select_features_shap(_quick, X_tr, all_feature_cols, k=top_k)
        fidx      = [all_feature_cols.index(f) for f in top_feats]
        X_tr_s    = X_tr[:, fidx]
        X_vl_s    = X_vl[:, fidx]

        # Train ensemble components
        xgb_m  = train_xgb_direction(X_tr_s, y_tr,  X_vl_s, y_vl, calibrate=False)
        lgbm_m = train_lgbm_direction(X_tr_s, y_tr, X_vl_s, y_vl, calibrate=False)

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_s)
        log_m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
        log_m.fit(X_tr_sc, y_tr)

        # Ensemble proba
        p_xgb  = xgb_m.predict_proba(X_vl_s)[:, 1]
        p_lgbm = lgbm_m.predict_proba(X_vl_s)[:, 1]
        p_log  = log_m.predict_proba(scaler.transform(X_vl_s))[:, 1]
        proba  = 0.4 * p_xgb + 0.4 * p_lgbm + 0.2 * p_log
        pred   = (proba >= 0.5).astype(int)

        metrics = cls_metrics(y_vl, pred, proba)
        records.append({
            "fold":        i,
            "sector":      sector,
            "target":      target_col,
            "train_start": tr["date"].iloc[0],
            "train_end":   tr["date"].iloc[-1],
            "val_start":   vl["date"].iloc[0],
            "val_end":     vl["date"].iloc[-1],
            "train_rows":  len(X_tr),
            "val_rows":    len(X_vl),
            **metrics,
        })

    return pd.DataFrame(records)


def cv_ensemble_all_sectors(
    df: pd.DataFrame,
    horizon: int = 3,
    n_folds: int = 5,
    top_k: int = DEFAULT_TOP_K_FEATURES,
) -> pd.DataFrame:
    """Run cv_ensemble_sector for all sectors and return combined DataFrame."""
    all_records = []
    for sector in SECTORS:
        print(f"  CV ensemble: {sector} | {horizon}d")
        result = cv_ensemble_sector(df, sector, horizon, n_folds=n_folds, top_k=top_k)
        all_records.append(result)
    return pd.concat(all_records, ignore_index=True) if all_records else pd.DataFrame()
