"""
GEOSTOCKS — Sector Model: Training, CV, and Baselines
=======================================================
Provides walk-forward cross-validation, baseline model training, and
a unified SectorModel wrapper used by both Session 9 (baselines) and
Session 10 (XGBoost / LightGBM).

Design
------
- One model per (sector, horizon, task) triple.
  e.g. (defense, 3d, direction) or (energy, 7d, return)
- Walk-forward CV: expanding window — each fold trains on all data up to
  a cutoff date and validates on the next N days.
- No look-ahead: features at date t use only data ≤ t-1 (enforced by
  the lagged feature construction in feature_engineering.py).
- Baselines: LogisticRegression (direction) + Ridge (return).
  These serve as the floor that XGBoost must beat in Session 10.

Public API
----------
    temporal_split(df, train_end, val_end)
        Single train/val/test split by date.

    walk_forward_cv(df, sector, target_col, model_fn, n_folds, min_train_days)
        Expanding-window CV returning per-fold metrics.

    train_logistic_baseline(X_train, y_train)  → fitted sklearn model
    train_ridge_baseline(X_train, y_train)      → fitted sklearn model

    SectorModel
        Unified wrapper: fit(), predict(), predict_proba(), save(), load()
        Works with any sklearn-compatible estimator.

    FEATURE_COLS
        Canonical list of feature columns (excludes targets, date, sector).
        Import this in notebooks to guarantee consistent column selection.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import MODELS_DIR

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

# Columns that are NEVER features (meta + targets)
_META_COLS = {"date", "sector"}
_TARGET_PREFIX = "target_"

# Walk-forward defaults
DEFAULT_N_FOLDS = 5
DEFAULT_MIN_TRAIN_DAYS = 90   # at least 90 trading days per fold
DEFAULT_FOLD_SIZE_DAYS = 45   # each validation fold covers ~45 trading days

# Horizons and tasks supported
HORIZONS = [3, 7]             # primary: 3d and 7d
ALL_HORIZONS = [1, 3, 5, 7]
TASKS = ["direction", "return"]

# Models directory for saving fitted models — imported from config.settings.MODELS_DIR


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """
    Return the canonical feature column list from a training dataframe.
    Excludes date, sector, and all target_ columns.
    """
    return [
        c for c in df.columns
        if c not in _META_COLS and not c.startswith(_TARGET_PREFIX)
    ]


# ─────────────────────────────────────────────────────────────
# 1. Temporal Split
# ─────────────────────────────────────────────────────────────

def temporal_split(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    sector: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a training dataframe into train / validation / test sets by date.

    Parameters
    ----------
    df : pd.DataFrame
        Full training dataset (all sectors).
    train_end : str
        Last date (inclusive) in the training set. e.g. "2025-09-30"
    val_end : str
        Last date (inclusive) in the validation set. e.g. "2025-12-31"
    sector : str, optional
        If provided, filter to a single sector before splitting.

    Returns
    -------
    (train_df, val_df, test_df)
        test_df = everything after val_end.
    """
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])

    if sector is not None:
        d = d[d["sector"] == sector]

    train_end_dt = pd.to_datetime(train_end)
    val_end_dt   = pd.to_datetime(val_end)

    train = d[d["date"] <= train_end_dt].reset_index(drop=True)
    val   = d[(d["date"] > train_end_dt) & (d["date"] <= val_end_dt)].reset_index(drop=True)
    test  = d[d["date"] > val_end_dt].reset_index(drop=True)

    return train, val, test


# ─────────────────────────────────────────────────────────────
# 2. Walk-Forward Cross-Validation
# ─────────────────────────────────────────────────────────────

@dataclass
class CVFold:
    """Metadata and results for one walk-forward CV fold."""
    fold_idx:    int
    sector:      str
    target_col:  str
    train_start: pd.Timestamp
    train_end:   pd.Timestamp
    val_start:   pd.Timestamp
    val_end:     pd.Timestamp
    train_rows:  int
    val_rows:    int
    metrics:     dict[str, float] = field(default_factory=dict)


def walk_forward_cv(
    df: pd.DataFrame,
    sector: str,
    target_col: str,
    model_fn: Callable[..., Any],
    n_folds: int = DEFAULT_N_FOLDS,
    min_train_days: int = DEFAULT_MIN_TRAIN_DAYS,
    fold_size_days: int = DEFAULT_FOLD_SIZE_DAYS,
    feature_cols: list[str] | None = None,
    eval_fn: Callable | None = None,
) -> list[CVFold]:
    """
    Walk-forward (expanding window) cross-validation for a single sector + target.

    Each fold:
      - Train on all data from start → cutoff
      - Validate on the next `fold_size_days` trading days
      - Advance cutoff by `fold_size_days`

    Parameters
    ----------
    df : pd.DataFrame
        Full training dataset.
    sector : str
        Sector to filter to.
    target_col : str
        Target column, e.g. "target_3d_direction".
    model_fn : callable
        Factory returning a fitted sklearn estimator.
        Called as: model_fn(X_train, y_train) → fitted model
    n_folds : int
        Number of walk-forward folds.
    min_train_days : int
        Minimum training rows required before the first fold begins.
    fold_size_days : int
        Number of rows per validation window.
    feature_cols : list[str], optional
        Columns to use as features. Defaults to get_feature_cols(df).
    eval_fn : callable, optional
        Called as eval_fn(y_true, y_pred, y_proba) → dict of metrics.
        Defaults to _default_eval_fn.

    Returns
    -------
    list[CVFold]
        One entry per fold, each with .metrics populated.
    """
    from models.evaluate import classification_metrics, regression_metrics

    if feature_cols is None:
        feature_cols = get_feature_cols(df)

    if eval_fn is None:
        is_classification = "direction" in target_col
        eval_fn = classification_metrics if is_classification else regression_metrics

    sec_df = df[df["sector"] == sector].copy()
    sec_df["date"] = pd.to_datetime(sec_df["date"])
    sec_df = sec_df.sort_values("date").reset_index(drop=True)

    n = len(sec_df)
    if n < min_train_days + fold_size_days:
        raise ValueError(
            f"Sector {sector!r} has only {n} rows — need at least "
            f"{min_train_days + fold_size_days} for walk-forward CV."
        )

    folds: list[CVFold] = []
    # First cutoff: leave enough room for n_folds validation windows
    first_cutoff = n - n_folds * fold_size_days
    first_cutoff = max(first_cutoff, min_train_days)

    for i in range(n_folds):
        train_end_idx = first_cutoff + i * fold_size_days - 1
        val_start_idx = train_end_idx + 1
        val_end_idx   = min(val_start_idx + fold_size_days - 1, n - 1)

        if val_start_idx >= n:
            break

        train_slice = sec_df.iloc[: train_end_idx + 1]
        val_slice   = sec_df.iloc[val_start_idx : val_end_idx + 1]

        X_train = train_slice[feature_cols].values
        y_train = train_slice[target_col].values
        X_val   = val_slice[feature_cols].values
        y_val   = val_slice[target_col].values

        # Drop rows with NaN in features
        train_mask = ~np.isnan(X_train).any(axis=1) & ~np.isnan(y_train)
        val_mask   = ~np.isnan(X_val).any(axis=1)   & ~np.isnan(y_val)
        X_train, y_train = X_train[train_mask], y_train[train_mask]
        X_val,   y_val   = X_val[val_mask],     y_val[val_mask]

        if len(X_train) < 10 or len(X_val) < 3:
            continue

        model = model_fn(X_train, y_train)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None

        metrics = eval_fn(y_val, y_pred, y_proba)

        fold = CVFold(
            fold_idx    = i,
            sector      = sector,
            target_col  = target_col,
            train_start = train_slice["date"].iloc[0],
            train_end   = train_slice["date"].iloc[-1],
            val_start   = val_slice["date"].iloc[0],
            val_end     = val_slice["date"].iloc[-1],
            train_rows  = len(X_train),
            val_rows    = len(X_val),
            metrics     = metrics,
        )
        folds.append(fold)

    return folds


def summarise_cv(folds: list[CVFold]) -> pd.DataFrame:
    """
    Convert a list of CVFold objects into a tidy summary DataFrame.
    One row per fold, metric columns from fold.metrics.
    """
    rows = []
    for f in folds:
        row = {
            "fold":        f.fold_idx,
            "sector":      f.sector,
            "target":      f.target_col,
            "train_start": f.train_start,
            "train_end":   f.train_end,
            "val_start":   f.val_start,
            "val_end":     f.val_end,
            "train_rows":  f.train_rows,
            "val_rows":    f.val_rows,
        }
        row.update(f.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 3. Baseline Model Factories
# ─────────────────────────────────────────────────────────────

def train_logistic_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 0.1,
    max_iter: int = 1000,
) -> Pipeline:
    """
    [Baseline — Direction] Logistic Regression with StandardScaler.

    Regularisation C=0.1 chosen to prevent overfitting on high-dimensional
    feature space (263 features, ~400 samples per sector).

    Returns a fitted sklearn Pipeline: StandardScaler → LogisticRegression.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver="lbfgs",
            class_weight="balanced",  # handles mild class imbalance
            random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_ridge_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
) -> Pipeline:
    """
    [Baseline — Return] Ridge Regression with StandardScaler.

    Returns a fitted sklearn Pipeline: StandardScaler → Ridge.
    Outputs raw predicted returns (not probabilities).
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg",    Ridge(alpha=alpha, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# ─────────────────────────────────────────────────────────────
# 4. SectorModel Wrapper
# ─────────────────────────────────────────────────────────────

class SectorModel:
    """
    Unified wrapper for a single (sector, horizon, task) model.

    Works with any sklearn-compatible estimator. Provides consistent
    fit / predict / predict_proba / save / load interface used by
    Session 9 (baselines) and Session 10 (XGBoost / LightGBM).

    Attributes
    ----------
    sector : str
    horizon : int         e.g. 3 or 7 (days)
    task : str            "direction" or "return"
    estimator : any       fitted sklearn-compatible model
    feature_cols : list   feature columns used during training
    train_rows : int
    train_date_range : tuple[str, str]
    cv_summary : pd.DataFrame | None
    """

    def __init__(
        self,
        sector: str,
        horizon: int,
        task: str,
        estimator: Any | None = None,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        if horizon not in ALL_HORIZONS:
            raise ValueError(f"horizon must be one of {ALL_HORIZONS}, got {horizon}")

        self.sector      = sector
        self.horizon     = horizon
        self.task        = task
        self.estimator   = estimator
        self.feature_cols: list[str] = []
        self.train_rows  = 0
        self.train_date_range: tuple[str, str] = ("", "")
        self.cv_summary: pd.DataFrame | None = None

    @property
    def target_col(self) -> str:
        if self.task == "direction":
            return f"target_{self.horizon}d_direction"
        return f"target_return_{self.horizon}d"

    @property
    def model_id(self) -> str:
        return f"{self.sector}_{self.horizon}d_{self.task}"

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: list[str] | None = None,
        model_fn: Callable | None = None,
    ) -> "SectorModel":
        """
        Fit the model on the provided dataframe (already filtered to this sector).

        Parameters
        ----------
        df : pd.DataFrame
            Training data for this sector.
        feature_cols : list[str], optional
            Columns to use. Defaults to get_feature_cols(df).
        model_fn : callable, optional
            Factory function(X_train, y_train) → fitted model.
            Defaults to train_logistic_baseline (direction) or train_ridge_baseline (return).
        """
        if feature_cols is None:
            feature_cols = get_feature_cols(df)

        if model_fn is None:
            model_fn = (
                train_logistic_baseline if self.task == "direction"
                else train_ridge_baseline
            )

        self.feature_cols = feature_cols

        X = df[feature_cols].values
        y = df[self.target_col].values

        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X, y = X[mask], y[mask]

        self.estimator = model_fn(X, y)
        self.train_rows = len(X)
        dates = pd.to_datetime(df["date"])
        self.train_date_range = (str(dates.min().date()), str(dates.max().date()))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict on a dataframe containing feature_cols."""
        X = df[self.feature_cols].values
        return self.estimator.predict(X)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray | None:
        """Predict class probabilities (direction models only)."""
        if not hasattr(self.estimator, "predict_proba"):
            return None
        X = df[self.feature_cols].values
        return self.estimator.predict_proba(X)[:, 1]

    def save(self, directory: Path | None = None) -> Path:
        """Pickle the model to models_dir/{model_id}.pkl."""
        out_dir = Path(directory or MODELS_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.model_id}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, model_id: str, directory: Path | None = None) -> "SectorModel":
        """Load a previously saved SectorModel."""
        out_dir = Path(directory or MODELS_DIR)
        path = out_dir / f"{model_id}.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)

    def __repr__(self) -> str:
        fitted = "fitted" if self.estimator else "unfitted"
        return (
            f"SectorModel({self.sector!r}, {self.horizon}d, {self.task!r}) "
            f"[{fitted}, {self.train_rows} rows]"
        )


# ─────────────────────────────────────────────────────────────
# 5. Batch Training Helpers
# ─────────────────────────────────────────────────────────────

SECTORS = ["airlines", "banking", "defense", "energy", "semiconductors"]


def train_all_baselines(
    df: pd.DataFrame,
    train_end: str = "2025-10-31",
    horizons: list[int] | None = None,
    save: bool = True,
) -> dict[str, SectorModel]:
    """
    Train Logistic + Ridge baselines for all sectors and horizons.

    Parameters
    ----------
    df : pd.DataFrame
        Full training dataset.
    train_end : str
        Cutoff date for the training window.
    horizons : list[int], optional
        Defaults to [3, 7].
    save : bool
        Whether to save fitted models to MODELS_DIR.

    Returns
    -------
    dict mapping model_id → SectorModel
    """
    if horizons is None:
        horizons = HORIZONS

    feature_cols = get_feature_cols(df)
    df["date"] = pd.to_datetime(df["date"])
    train_df = df[df["date"] <= pd.to_datetime(train_end)]

    models: dict[str, SectorModel] = {}

    for sector in SECTORS:
        sec_train = train_df[train_df["sector"] == sector]
        if len(sec_train) < DEFAULT_MIN_TRAIN_DAYS:
            print(f"  ⚠ {sector}: only {len(sec_train)} rows — skipping")
            continue

        for horizon in horizons:
            for task in TASKS:
                sm = SectorModel(sector=sector, horizon=horizon, task=task)
                model_fn = (
                    train_logistic_baseline if task == "direction"
                    else train_ridge_baseline
                )
                sm.fit(sec_train, feature_cols=feature_cols, model_fn=model_fn)
                models[sm.model_id] = sm
                if save:
                    sm.save()
                print(f"  ✓ {sm.model_id:40s}  trained on {sm.train_rows} rows")

    return models


def run_cv_all_sectors(
    df: pd.DataFrame,
    target_col: str = "target_3d_direction",
    model_fn: Callable | None = None,
    n_folds: int = DEFAULT_N_FOLDS,
) -> pd.DataFrame:
    """
    Run walk-forward CV for all sectors on a given target column.

    Returns
    -------
    pd.DataFrame
        Tidy summary: one row per (sector, fold) with metrics.
    """
    from models.evaluate import classification_metrics, regression_metrics

    if model_fn is None:
        is_cls = "direction" in target_col
        model_fn = train_logistic_baseline if is_cls else train_ridge_baseline
        eval_fn  = classification_metrics  if is_cls else regression_metrics
    else:
        is_cls = "direction" in target_col
        eval_fn = classification_metrics if is_cls else regression_metrics

    all_folds: list[CVFold] = []
    for sector in SECTORS:
        print(f"  CV: {sector} | {target_col}")
        try:
            folds = walk_forward_cv(
                df=df,
                sector=sector,
                target_col=target_col,
                model_fn=model_fn,
                n_folds=n_folds,
                eval_fn=eval_fn,
            )
            all_folds.extend(folds)
        except ValueError as e:
            print(f"    ⚠ {e}")

    return summarise_cv(all_folds)


def sector_baseline_report(
    df: pd.DataFrame,
    train_end: str = "2025-10-31",
    horizons: list[int] | None = None,
    save_dir: Path | None = None,
) -> dict:
    """
    Convenience wrapper: trains baselines for all sectors × horizons,
    runs walk-forward CV for direction + return targets, and returns
    a combined results dict.

    Returns
    -------
    dict with keys:
      "models"  → dict[model_id, SectorModel]
      "cv_3d"   → pd.DataFrame  (CV results for 3d direction)
      "cv_7d"   → pd.DataFrame  (CV results for 7d direction)
    """
    models = train_all_baselines(df, train_end=train_end, horizons=horizons or HORIZONS, save=save_dir is not None)
    cv_3d  = run_cv_all_sectors(df, target_col="target_3d_direction")
    cv_7d  = run_cv_all_sectors(df, target_col="target_7d_direction")
    return {"models": models, "cv_3d": cv_3d, "cv_7d": cv_7d}
