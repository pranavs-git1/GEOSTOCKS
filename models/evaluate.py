"""
GEOSTOCKS — Model Evaluation
==============================
Unified metrics, reporting, and backtesting for sector direction/return models.

Functions
---------
    classification_metrics(y_true, y_pred, y_proba)  → dict
        accuracy, f1, precision, recall, roc_auc, log_loss

    regression_metrics(y_true, y_pred, y_proba=None) → dict
        mae, rmse, r2, directional_accuracy, ic (Spearman)

    print_cv_summary(cv_df)
        Pretty-print mean ± std across CV folds per sector.

    backtest(df, models, benchmark_col, cost_bps)    → pd.DataFrame
        Simple long/flat backtest: go long sector when model predicts up.
        Returns daily PnL, cumulative returns, Sharpe, max drawdown.

    sector_backtest_summary(bt_df)                   → pd.DataFrame
        Aggregate backtest stats per sector.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# ─────────────────────────────────────────────────────────────
# 1. Classification Metrics
# ─────────────────────────────────────────────────────────────

def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute classification metrics for direction prediction.

    Parameters
    ----------
    y_true  : binary array (0/1)
    y_pred  : binary predictions
    y_proba : probability of class 1 (optional — enables AUC + log_loss)

    Returns
    -------
    dict with keys: accuracy, f1, precision, recall, roc_auc, log_loss
    """
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score,
        recall_score, roc_auc_score, log_loss,
    )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics: dict[str, float] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        metrics["accuracy"]  = float(accuracy_score(y_true, y_pred))
        metrics["f1"]        = float(f1_score(y_true, y_pred, zero_division=0))
        metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics["recall"]    = float(recall_score(y_true, y_pred, zero_division=0))

        if y_proba is not None and len(np.unique(y_true)) > 1:
            metrics["roc_auc"]  = float(roc_auc_score(y_true, y_proba))
            metrics["log_loss"] = float(log_loss(y_true, y_proba))
        else:
            metrics["roc_auc"]  = float("nan")
            metrics["log_loss"] = float("nan")

    return metrics


# ─────────────────────────────────────────────────────────────
# 2. Regression Metrics
# ─────────────────────────────────────────────────────────────

def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,  # unused, for uniform signature
) -> dict[str, float]:
    """
    Compute regression metrics for return prediction.

    Parameters
    ----------
    y_true : actual returns (float)
    y_pred : predicted returns (float)

    Returns
    -------
    dict with keys: mae, rmse, r2, directional_accuracy, ic
        ic = Spearman Information Coefficient (rank correlation)
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]

    if len(y_true) < 2:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan,
                "directional_accuracy": np.nan, "ic": np.nan}

    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2   = float(r2_score(y_true, y_pred))

    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)))

    ic, _ = stats.spearmanr(y_true, y_pred)
    ic = float(ic) if not np.isnan(ic) else 0.0

    return {
        "mae":                  mae,
        "rmse":                 rmse,
        "r2":                   r2,
        "directional_accuracy": dir_acc,
        "ic":                   ic,
    }


# ─────────────────────────────────────────────────────────────
# 3. CV Summary Printer
# ─────────────────────────────────────────────────────────────

def print_cv_summary(cv_df: pd.DataFrame, metric_cols: list[str] | None = None) -> None:
    """
    Pretty-print mean ± std of each metric across CV folds, grouped by sector.

    Parameters
    ----------
    cv_df : pd.DataFrame
        Output of summarise_cv() — one row per (sector, fold).
    metric_cols : list[str], optional
        Subset of metric columns to display. Auto-detected if None.
    """
    if cv_df.empty:
        print("  (no CV results)")
        return

    non_metric = {"fold", "sector", "target", "train_start", "train_end",
                  "val_start", "val_end", "train_rows", "val_rows"}
    if metric_cols is None:
        metric_cols = [c for c in cv_df.columns if c not in non_metric]

    targets = cv_df["target"].unique() if "target" in cv_df.columns else [""]
    for target in targets:
        sub = cv_df[cv_df["target"] == target] if "target" in cv_df.columns else cv_df
        print(f"\n{'─'*60}")
        print(f"Target: {target}")
        print(f"{'─'*60}")
        header = f"{'Sector':<18}" + "".join(f"{m:>14}" for m in metric_cols)
        print(header)
        print("─" * len(header))
        for sector in sorted(sub["sector"].unique()):
            row = sub[sub["sector"] == sector][metric_cols]
            means = row.mean()
            stds  = row.std()
            line = f"{sector:<18}"
            for m in metric_cols:
                val = f"{means[m]:.3f}±{stds[m]:.3f}" if not np.isnan(means[m]) else "  n/a"
                line += f"{val:>14}"
            print(line)


# ─────────────────────────────────────────────────────────────
# 4. Backtest Engine
# ─────────────────────────────────────────────────────────────

def backtest(
    df: pd.DataFrame,
    models: dict[str, Any],
    horizon: int = 3,
    cost_bps: float = 5.0,
    benchmark_col: str = "sp500_daily_return",
) -> pd.DataFrame:
    """
    Simple long/flat backtest using direction model predictions.

    Strategy: at each date, go LONG the sector if model predicts up (1),
    FLAT otherwise. Hold for `horizon` days. Apply round-trip cost of
    `cost_bps` basis points when position changes.

    Parameters
    ----------
    df : pd.DataFrame
        Test portion of the training dataset (date, sector, features, targets).
    models : dict
        mapping model_id → SectorModel (already fitted).
        e.g. {"airlines_3d_direction": SectorModel(...)}
    horizon : int
        Prediction horizon matching models.
    cost_bps : float
        Round-trip transaction cost in basis points (default 5 bps).
    benchmark_col : str
        Column in df to use as daily benchmark return.

    Returns
    -------
    pd.DataFrame
        Columns: date, sector, prediction, actual_return, strategy_return,
                 benchmark_return, cumulative_strategy, cumulative_benchmark.
    """
    cost = cost_bps / 10_000
    records = []

    for sector in sorted(df["sector"].unique()):
        model_id = f"{sector}_{horizon}d_direction"
        if model_id not in models:
            continue

        model = models[model_id]
        sec_df = df[df["sector"] == sector].sort_values("date").copy()

        feature_cols = model.feature_cols
        missing = [c for c in feature_cols if c not in sec_df.columns]
        if missing:
            continue

        preds = model.predict(sec_df)
        actual_col = f"target_return_{horizon}d"
        if actual_col not in sec_df.columns:
            continue

        actuals = sec_df[actual_col].values
        # sp500_daily_return is stored in percentage (e.g. 0.18 = 0.18%), convert to decimal
        bench_raw = sec_df[benchmark_col].values if benchmark_col in sec_df.columns else np.zeros(len(sec_df))
        bench = bench_raw / 100.0 if benchmark_col in sec_df.columns and sec_df[benchmark_col].abs().mean() > 0.1 else bench_raw
        dates   = sec_df["date"].values

        prev_signal = 0
        for i in range(len(sec_df)):
            signal = int(preds[i])
            trade  = 1 if signal != prev_signal else 0
            strat_ret = signal * actuals[i] - trade * cost
            prev_signal = signal
            records.append({
                "date":             pd.to_datetime(dates[i]),
                "sector":           sector,
                "prediction":       signal,
                "actual_return":    float(actuals[i]),
                "strategy_return":  float(strat_ret),
                "benchmark_return": float(bench[i]),
            })

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records).sort_values(["sector", "date"])

    # Cumulative returns per sector
    for sector in result["sector"].unique():
        mask = result["sector"] == sector
        result.loc[mask, "cumulative_strategy"]  = (1 + result.loc[mask, "strategy_return"]).cumprod()
        result.loc[mask, "cumulative_benchmark"] = (1 + result.loc[mask, "benchmark_return"]).cumprod()

    return result.reset_index(drop=True)


def sector_backtest_summary(bt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-sector backtest stats: total return, Sharpe, max drawdown, hit rate.

    Parameters
    ----------
    bt_df : pd.DataFrame
        Output of backtest().

    Returns
    -------
    pd.DataFrame
        One row per sector.
    """
    rows = []
    for sector in sorted(bt_df["sector"].unique()):
        sub = bt_df[bt_df["sector"] == sector].sort_values("date")
        r = sub["strategy_return"].values

        total_ret   = float((1 + sub["strategy_return"]).prod() - 1)
        bench_ret   = float((1 + sub["benchmark_return"]).prod() - 1)
        n_days      = len(r)
        ann_factor  = np.sqrt(252)

        # Sharpe (annualised, assume 0 risk-free)
        sharpe = (r.mean() / (r.std() + 1e-8)) * ann_factor if len(r) > 1 else 0.0

        # Max drawdown
        cum = (1 + sub["strategy_return"]).cumprod().values
        peak = np.maximum.accumulate(cum)
        dd   = (cum - peak) / (peak + 1e-8)
        max_dd = float(dd.min())

        # Hit rate: fraction of days where we correctly predicted direction
        hit_rate = float((sub["prediction"] == (sub["actual_return"] > 0).astype(int)).mean())

        rows.append({
            "sector":             sector,
            "n_days":             n_days,
            "total_return_pct":   round(total_ret * 100, 2),
            "benchmark_ret_pct":  round(bench_ret * 100, 2),
            "excess_ret_pct":     round((total_ret - bench_ret) * 100, 2),
            "sharpe":             round(float(sharpe), 3),
            "max_drawdown_pct":   round(max_dd * 100, 2),
            "hit_rate_pct":       round(hit_rate * 100, 1),
        })

    return pd.DataFrame(rows).set_index("sector")


# ─────────────────────────────────────────────────────────────
# 5. Confidence Calibration
# ─────────────────────────────────────────────────────────────

def compute_calibration_curve(
    bt_df: pd.DataFrame,
    n_bins: int = 6,
    min_samples: int = 5,
) -> list[dict]:
    """
    Bin backtest predictions by model confidence and compute actual hit rate per bin.

    Tells you: "When the model says 65% UP, how often is it actually right?"
    The ideal calibrated model tracks the diagonal (predicted_conf == actual_hit_rate).

    Parameters
    ----------
    bt_df : pd.DataFrame
        Output of backtest() — must have columns:
            'ensemble_confidence' (float 0–1), 'actual_return' (float), 'prediction' (int 0/1)
    n_bins : int
        Number of confidence bins between 0.5 and 1.0 (default 6 → ~8.3% wide bins)
    min_samples : int
        Minimum samples in a bin to include it (avoids noise in sparse bins)

    Returns
    -------
    list[dict] with keys: bin_label, predicted_conf, actual_hit_rate, n_samples
    """
    if "ensemble_confidence" not in bt_df.columns:
        return []

    df = bt_df.copy()
    df["correct"] = (df["prediction"] == (df["actual_return"] > 0).astype(int)).astype(int)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    results = []

    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        mask = (df["ensemble_confidence"] >= lo) & (df["ensemble_confidence"] < hi)
        subset = df[mask]

        if len(subset) < min_samples:
            continue

        mid = (lo + hi) / 2
        actual_hr = float(subset["correct"].mean())
        results.append({
            "bin_label":       f"{lo*100:.0f}–{hi*100:.0f}%",
            "predicted_conf":  round(mid * 100, 1),
            "actual_hit_rate": round(actual_hr * 100, 1),
            "n_samples":       int(len(subset)),
        })

    return results
