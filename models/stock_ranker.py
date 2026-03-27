"""
GEOSTOCKS — Stock Ranker
=========================
Session 11: rank individual tickers within sectors the ensemble predicts will move UP.

DESIGN
------
The ensemble model operates at the *sector* level (one prediction per sector per day).
This module bridges sector-level signals → individual stock picks by scoring each
ticker on four dimensions:

  1. Risk-adjusted momentum  : return_3d / volatility_20d  (recent move per unit risk)
  2. Relative sector strength: ticker return_3d vs sector-median return_3d
  3. Volume confirmation     : volume_ratio − 1 (>0 = above-average institutional flow)
  4. Volatility penalty      : 1 / (1 + volatility_20d)  (lower vol = more stable pick)

Composite score (equal weights by default):
    score = w_mom * momentum_score
          + w_rel * relative_strength
          + w_vol * volume_confirmation
          + w_stab * stability_score

Within each predicted-UP sector, tickers are ranked descending by composite score.
The function returns the top-N picks with scores and per-ticker SHAP narratives.

Public API
----------
    rank_tickers_in_sector(sector, date, market_df, n_top) → pd.DataFrame
    generate_rankings(ensembles, market_df, training_df, date, horizon) → pd.DataFrame
    format_ranking_for_llm(ranked_df) → list[dict]
    run_stock_ranker_backtest(ensembles, market_df, training_df, start, end, horizon)
        → pd.DataFrame
"""

from __future__ import annotations

import warnings
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import shap as _shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False



# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

SECTORS = ["airlines", "banking", "defense", "energy", "semiconductors"]

# ETF tickers excluded from individual-stock ranking
ETF_TICKERS: dict[str, str] = {
    "JETS":  "airlines",
    "KBE":   "banking",
    "ITA":   "defense",
    "XLE":   "energy",
    "SOXX":  "semiconductors",
}

# Default composite score weights
DEFAULT_WEIGHTS: dict[str, float] = {
    "momentum":   0.35,   # risk-adjusted 3d momentum
    "relative":   0.30,   # vs sector median
    "volume":     0.20,   # volume confirmation
    "stability":  0.15,   # low-volatility preference
}

# How many days back to look for the "latest" row when date is not exact
LOOKBACK_TOLERANCE = 5

# Minimum valid tickers per sector to produce a ranking
MIN_TICKERS_FOR_RANK = 2


# ─────────────────────────────────────────────────────────────
# 1. Single-date, single-sector ranking
# ─────────────────────────────────────────────────────────────

def _get_sector_snapshot(
    sector: str,
    date: str | pd.Timestamp,
    market_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return one row per non-ETF ticker in `sector` for the given date.
    If exact date not found, falls back to the nearest prior trading day
    within LOOKBACK_TOLERANCE days.

    Returns empty DataFrame if no data found.
    """
    ts = pd.Timestamp(date)
    df = market_df[
        (market_df["sector"] == sector)
        & (~market_df["ticker"].isin(ETF_TICKERS))
        & (market_df["is_etf"] == False)  # noqa: E712
    ].copy()

    # Try exact date first
    snap = df[df["date"] == ts]
    if not snap.empty:
        return snap

    # Fall back to nearest prior day
    for lag in range(1, LOOKBACK_TOLERANCE + 1):
        snap = df[df["date"] == ts - timedelta(days=lag)]
        if not snap.empty:
            return snap

    return pd.DataFrame()


def _score_tickers(snap: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """
    Compute composite ranking score for each ticker in the snapshot.

    Parameters
    ----------
    snap    : DataFrame with columns: ticker, daily_return, return_3d, return_7d,
              volatility_20d, volume_ratio
    weights : contribution of each sub-score

    Returns
    -------
    DataFrame with the original columns plus:
        momentum_score, relative_score, volume_score, stability_score, composite_score
    """
    df = snap.copy()

    # Guard: drop rows missing critical fields
    required = ["return_3d", "volatility_20d", "volume_ratio"]
    df = df.dropna(subset=required)
    if df.empty:
        return df

    vol = df["volatility_20d"].clip(lower=1e-6)

    # 1. Risk-adjusted momentum
    df["momentum_score"] = df["return_3d"] / vol

    # 2. Relative sector strength (vs median)
    sector_median_3d = df["return_3d"].median()
    df["relative_score"] = df["return_3d"] - sector_median_3d

    # 3. Volume confirmation (excess above average; bounded at -1)
    df["volume_score"] = df["volume_ratio"] - 1.0

    # 4. Stability (lower volatility = higher score)
    df["stability_score"] = 1.0 / (1.0 + vol)

    # Normalise each sub-score to [0, 1] (min-max) before combining
    for col in ["momentum_score", "relative_score", "volume_score", "stability_score"]:
        col_range = df[col].max() - df[col].min()
        if col_range > 1e-10:
            df[col] = (df[col] - df[col].min()) / col_range
        else:
            df[col] = 0.5  # all equal → neutral score

    df["composite_score"] = (
        weights["momentum"]  * df["momentum_score"]
        + weights["relative"]  * df["relative_score"]
        + weights["volume"]    * df["volume_score"]
        + weights["stability"] * df["stability_score"]
    )

    return df


def rank_tickers_in_sector(
    sector: str,
    date: str | pd.Timestamp,
    market_df: pd.DataFrame,
    n_top: int = 5,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Rank non-ETF tickers within a sector on the given date.

    Args:
        sector    : one of SECTORS
        date      : target date (will fall back to nearest prior trading day)
        market_df : full market.parquet DataFrame
        n_top     : how many top picks to return (0 = return all)
        weights   : sub-score weights (default: DEFAULT_WEIGHTS)

    Returns:
        DataFrame sorted by composite_score descending, with columns:
            rank, ticker, sector, date, return_3d, return_7d, daily_return,
            volatility_20d, volume_ratio, momentum_score, relative_score,
            volume_score, stability_score, composite_score

    Example:
        >>> ranked = rank_tickers_in_sector("defense", "2026-03-12", market_df, n_top=5)
        >>> ranked[["rank", "ticker", "composite_score"]]
    """
    w = weights or DEFAULT_WEIGHTS
    snap = _get_sector_snapshot(sector, date, market_df)

    if snap.empty or len(snap) < MIN_TICKERS_FOR_RANK:
        return pd.DataFrame()

    scored = _score_tickers(snap, w)
    if scored.empty:
        return pd.DataFrame()

    scored = scored.sort_values("composite_score", ascending=False).reset_index(drop=True)
    scored.insert(0, "rank", range(1, len(scored) + 1))

    cols = [
        "rank", "ticker", "sector", "date",
        "daily_return", "return_3d", "return_7d",
        "volatility_20d", "volume_ratio",
        "momentum_score", "relative_score", "volume_score",
        "stability_score", "composite_score",
    ]
    scored = scored[[c for c in cols if c in scored.columns]]

    if n_top and n_top > 0:
        scored = scored.head(n_top)

    return scored.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 2. Multi-sector rankings driven by ensemble predictions
# ─────────────────────────────────────────────────────────────

def generate_rankings(
    ensembles: dict[str, Any],          # model_id → EnsembleModel
    market_df: pd.DataFrame,
    training_df: pd.DataFrame,          # sector-level training_dataset.parquet
    date: str | pd.Timestamp,
    horizon: int = 7,
    n_top: int = 5,
    min_confidence: float = 0.52,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    For a given date, run ensemble predictions for all sectors and return
    a ranked DataFrame of individual stock picks from predicted-UP sectors.

    Args:
        ensembles       : dict mapping "{sector}_{horizon}d_ensemble" → EnsembleModel
        market_df       : market.parquet with ticker-level daily data
        training_df     : training_dataset.parquet (sector-level features)
        date            : the date to predict for
        horizon         : 3 or 7 (must match saved ensembles)
        n_top           : top picks per predicted-UP sector
        min_confidence  : ensemble proba threshold (>=) to count as UP
        weights         : sub-score weights for ranking

    Returns:
        DataFrame with columns:
            rank, ticker, sector, date, composite_score, ensemble_confidence,
            ensemble_direction, return_3d, return_7d, volatility_20d, volume_ratio,
            momentum_score, relative_score, volume_score, stability_score

    Notes:
        - Sectors predicted DOWN or with confidence < min_confidence are skipped.
        - If no ensemble for a sector is found, that sector is skipped silently.
    """
    ts = pd.Timestamp(date)
    w = weights or DEFAULT_WEIGHTS
    all_rows = []
    feature_row_cache: dict[str, np.ndarray] = {}  # sector → X array for SHAP

    for sector in SECTORS:
        model_id = f"{sector}_{horizon}d_ensemble"
        ens = ensembles.get(model_id)
        if ens is None:
            continue

        # Get the sector feature row closest to `date`
        sec_train = training_df[training_df["sector"] == sector].copy()
        sec_train["date"] = pd.to_datetime(sec_train["date"])

        row_exact = sec_train[sec_train["date"] == ts]
        if row_exact.empty:
            past = sec_train[sec_train["date"] < ts].sort_values("date")
            if past.empty:
                continue
            row_exact = past.tail(1)

        feature_row = row_exact.iloc[-1:]

        # Select only the ensemble's feature_cols
        feat_cols = ens.feature_cols
        missing = [f for f in feat_cols if f not in feature_row.columns]
        if missing:
            # Fill missing feature cols with 0 (best-effort)
            for m in missing:
                feature_row = feature_row.copy()
                feature_row[m] = 0.0

        # Build a clean float DataFrame for prediction
        X_df = feature_row[feat_cols].copy()
        X_df = X_df.fillna(0.0)
        for col in X_df.columns:
            X_df[col] = pd.to_numeric(X_df[col], errors='coerce').fillna(0.0)

        # Cache as numpy array for SHAP
        X_np = X_df.values.astype(float)
        feature_row_cache[sector] = X_np

        # predict_proba: try DataFrame first (SectorModel), then numpy (EnsembleModel)
        proba = None
        for _input in (X_df, X_np):
            try:
                _out = ens.predict_proba(_input)
                proba = float(_out[0])
                break
            except Exception:
                continue
        if proba is None:
            continue
        direction = "UP" if proba >= min_confidence else "DOWN"

        if direction != "UP":
            continue

        # Rank tickers in this sector
        ranked = rank_tickers_in_sector(sector, date, market_df, n_top=n_top, weights=w)
        if ranked.empty:
            continue

        ranked["ensemble_confidence"] = proba
        ranked["ensemble_direction"] = direction
        all_rows.append(ranked)

    if not all_rows:
        return pd.DataFrame()

    result = pd.concat(all_rows, ignore_index=True)

    # Global cross-sector rank: sort by confidence first, then composite score
    result = result.sort_values(
        ["ensemble_confidence", "composite_score"], ascending=[False, False]
    ).reset_index(drop=True)
    result.insert(0, "global_rank", range(1, len(result) + 1))

    # Attach SHAP drivers for each sector row
    result["shap_drivers"] = result.apply(
        lambda row: _get_shap_drivers(ensembles, row["sector"], horizon, feature_row_cache),
        axis=1,
    )

    return result


# ─────────────────────────────────────────────────────────────
# 2b. SHAP drivers helper
# ─────────────────────────────────────────────────────────────

def _get_shap_drivers(
    ensembles: dict[str, Any],
    sector: str,
    horizon: int,
    feature_row_cache: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """
    Return top-5 SHAP feature contributions for the sector's XGBoost sub-model.
    Falls back to empty list if SHAP not available or model missing.

    Returns list of dicts: [{feature, value, direction, rank}]
    """
    if not _SHAP_AVAILABLE:
        return []

    model_id = f"{sector}_{horizon}d_ensemble"
    ens = ensembles.get(model_id)
    if ens is None:
        return []

    # Resolve the underlying XGBoost model — works for both EnsembleModel and SectorModel
    xgb_model = None
    if hasattr(ens, 'models') and isinstance(ens.models, dict):
        # EnsembleModel — has .models dict with "xgb" key
        xgb_model = ens.models.get("xgb")
    elif hasattr(ens, 'estimator'):
        # SectorModel — has .estimator which may be XGBClassifier (possibly calibrated)
        estimator = ens.estimator
        # Unwrap CalibratedClassifierCV if needed
        if hasattr(estimator, 'estimator'):
            estimator = estimator.estimator
        if hasattr(estimator, 'base_estimator'):
            estimator = estimator.base_estimator
        # Accept if it looks like an XGB model
        if hasattr(estimator, 'get_booster'):
            xgb_model = estimator

    if xgb_model is None:
        return []

    X = feature_row_cache.get(sector)
    if X is None:
        return []

    feat_cols = ens.feature_cols

    try:
        explainer = _shap.TreeExplainer(xgb_model)
        shap_vals = explainer.shap_values(X)  # shape (1, n_features)
        sv = shap_vals[0] if shap_vals.ndim == 2 else shap_vals

        # Sort by absolute magnitude, take top 5
        top_idx = np.argsort(np.abs(sv))[::-1][:5]
        drivers = []
        for rank_i, idx in enumerate(top_idx, 1):
            feat = feat_cols[idx] if idx < len(feat_cols) else f"feature_{idx}"
            val = float(sv[idx])
            drivers.append({
                "feature": feat,
                "value": round(val, 4),
                "direction": "↑" if val > 0 else "↓",
                "rank": rank_i,
            })
        return drivers
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────
# 3. LLM wiring helpers
# ─────────────────────────────────────────────────────────────

def format_ranking_for_llm(
    ranked_df: pd.DataFrame,
    sector: str | None = None,
) -> list[dict[str, Any]]:
    """
    Convert a rankings DataFrame into a list of dicts suitable for
    passing to llm_utils.explain_prediction() or for JSON export.

    Each dict has keys: ticker, sector, rank, composite_score,
    ensemble_confidence, ensemble_direction, return_3d, return_7d,
    volatility_20d, volume_ratio.

    Args:
        ranked_df : output of generate_rankings() or rank_tickers_in_sector()
        sector    : if provided, filter to that sector

    Returns:
        List of ticker summary dicts, one per row.

    Example:
        >>> rows = format_ranking_for_llm(ranked_df, sector="defense")
        >>> explain_prediction("defense", "UP", 0.74,
        ...     [{"feature": r["ticker"], "value": r["composite_score"],
        ...       "shap_value": r["momentum_score"],
        ...       "description": f"{r['ticker']} momentum score"}
        ...      for r in rows[:5]])
    """
    df = ranked_df.copy()
    if sector:
        df = df[df["sector"] == sector]

    out = []
    for _, row in df.iterrows():
        out.append({
            "ticker":               row.get("ticker", ""),
            "sector":               row.get("sector", ""),
            "rank":                 int(row.get("rank", 0)),
            "composite_score":      float(row.get("composite_score", 0)),
            "ensemble_confidence":  float(row.get("ensemble_confidence", 0)),
            "ensemble_direction":   str(row.get("ensemble_direction", "")),
            "return_3d":            float(row.get("return_3d", 0)),
            "return_7d":            float(row.get("return_7d", 0)),
            "volatility_20d":       float(row.get("volatility_20d", 0)),
            "volume_ratio":         float(row.get("volume_ratio", 0)),
            "momentum_score":       float(row.get("momentum_score", 0)),
            "relative_score":       float(row.get("relative_score", 0)),
            "volume_score":         float(row.get("volume_score", 0)),
            "stability_score":      float(row.get("stability_score", 0)),
        })
    return out


def build_shap_top5_for_llm(
    ranked_row: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Convert a single ranked ticker dict (from format_ranking_for_llm) into
    the shap_top list format expected by llm_utils.explain_prediction().

    Returns a list of 4 dicts (one per sub-score) ordered by score magnitude.

    Example:
        >>> rows = format_ranking_for_llm(ranked_df)
        >>> shap_top5 = build_shap_top5_for_llm(rows[0])
        >>> explain_prediction(rows[0]["sector"], "UP", rows[0]["ensemble_confidence"], shap_top5)
    """
    sub_scores = [
        {
            "feature":     "momentum_score",
            "description": f"{ranked_row['ticker']} risk-adjusted 3-day momentum",
            "value":       round(ranked_row["return_3d"] * 100, 2),
            "shap_value":  round(ranked_row["momentum_score"], 4),
        },
        {
            "feature":     "relative_score",
            "description": f"{ranked_row['ticker']} strength vs sector median",
            "value":       round(ranked_row["return_3d"] * 100, 2),
            "shap_value":  round(ranked_row["relative_score"], 4),
        },
        {
            "feature":     "volume_score",
            "description": f"{ranked_row['ticker']} volume ratio (institutional flow)",
            "value":       round(ranked_row["volume_ratio"], 3),
            "shap_value":  round(ranked_row["volume_score"], 4),
        },
        {
            "feature":     "stability_score",
            "description": f"{ranked_row['ticker']} low-volatility stability",
            "value":       round(ranked_row["volatility_20d"] * 100, 2),
            "shap_value":  round(ranked_row["stability_score"], 4),
        },
    ]
    # Sort by shap magnitude descending
    return sorted(sub_scores, key=lambda x: abs(x["shap_value"]), reverse=True)


# ─────────────────────────────────────────────────────────────
# 4. Backtesting the ranker
# ─────────────────────────────────────────────────────────────

def run_stock_ranker_backtest(
    ensembles: dict[str, Any],
    market_df: pd.DataFrame,
    training_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    horizon: int = 7,
    n_top: int = 5,
    min_confidence: float = 0.52,
    rebalance_freq: str = "W",   # 'D' = daily, 'W' = weekly
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Walk-forward backtest of the stock ranker.

    On each rebalance date:
      1. Run generate_rankings() to get top-N tickers across predicted-UP sectors.
      2. Record the *forward* return of those tickers over `horizon` calendar days.
      3. Compare vs an equal-weighted all-stock benchmark.

    Args:
        ensembles      : {model_id: EnsembleModel} from train_all_advanced()
        market_df      : market.parquet
        training_df    : training_dataset.parquet
        start_date     : first rebalance date
        end_date       : last rebalance date
        horizon        : forward return window (days)
        n_top          : number of picks per predicted-UP sector
        min_confidence : ensemble confidence threshold
        rebalance_freq : 'D' (daily), 'W' (weekly), 'M' (monthly)
        weights        : sub-score weights for ranking

    Returns:
        DataFrame with columns:
            date, sector, ticker, composite_score, ensemble_confidence,
            return_3d, return_7d, forward_return, benchmark_return,
            excess_return

    Notes:
        - forward_return uses return_7d or return_3d from market_df at `date + horizon`.
        - benchmark_return is the equal-weighted mean of ALL non-ETF tickers' return at
          the same horizon.
        - Results are best interpreted as signal quality, not a live trading P&L.
    """
    ts_start = pd.Timestamp(start_date)
    ts_end   = pd.Timestamp(end_date)

    # Build list of rebalance dates
    trading_dates = (
        market_df[~market_df["is_etf"]]["date"]
        .drop_duplicates()
        .sort_values()
    )
    trading_dates = trading_dates[
        (trading_dates >= ts_start) & (trading_dates <= ts_end)
    ]

    # Resample to rebalance_freq
    if rebalance_freq == "W":
        # Keep one date per ISO week
        td_df = pd.DataFrame({"date": trading_dates})
        td_df["week"] = td_df["date"].dt.isocalendar().week.astype(int)
        td_df["year"] = td_df["date"].dt.isocalendar().year.astype(int)
        rebalance_dates = (
            td_df.groupby(["year", "week"])["date"].first().values
        )
    elif rebalance_freq == "M":
        td_df = pd.DataFrame({"date": trading_dates})
        td_df["month"] = td_df["date"].dt.to_period("M")
        rebalance_dates = td_df.groupby("month")["date"].first().values
    else:
        rebalance_dates = trading_dates.values

    forward_col = f"return_{min(horizon, 7)}d" if horizon >= 3 else "return_3d"

    all_records = []

    for rb_date in rebalance_dates:
        rb_ts = pd.Timestamp(rb_date)

        # Run ranker
        ranked = generate_rankings(
            ensembles, market_df, training_df,
            date=rb_ts, horizon=horizon,
            n_top=n_top, min_confidence=min_confidence,
            weights=weights,
        )

        if ranked.empty:
            continue

        # Compute benchmark: equal-weighted mean of all non-ETF stocks at rb_date
        bench_snap = market_df[
            (market_df["date"] == rb_ts)
            & (~market_df["is_etf"])
        ]
        if bench_snap.empty:
            # Fall back to nearest prior day within tolerance
            for lag in range(1, LOOKBACK_TOLERANCE + 1):
                bench_snap = market_df[
                    (market_df["date"] == rb_ts - timedelta(days=lag))
                    & (~market_df["is_etf"])
                ]
                if not bench_snap.empty:
                    break

        benchmark_return = (
            bench_snap[forward_col].mean() if not bench_snap.empty else np.nan
        )

        # Attach forward return and benchmark to each pick
        for _, row in ranked.iterrows():
            ticker = row["ticker"]
            # Forward return: look up this ticker's forward_col at rb_date
            tk_snap = market_df[
                (market_df["ticker"] == ticker)
                & (market_df["date"] == rb_ts)
            ]
            if tk_snap.empty:
                fwd_ret = np.nan
            else:
                fwd_ret = float(tk_snap.iloc[0][forward_col])

            all_records.append({
                "date":               rb_ts,
                "sector":             row.get("sector", ""),
                "ticker":             ticker,
                "composite_score":    row.get("composite_score", 0),
                "ensemble_confidence": row.get("ensemble_confidence", 0),
                "return_3d":          row.get("return_3d", 0),
                "return_7d":          row.get("return_7d", 0),
                "forward_return":     fwd_ret,
                "benchmark_return":   benchmark_return,
                "excess_return":      fwd_ret - benchmark_return
                                      if not np.isnan(fwd_ret) and not np.isnan(benchmark_return)
                                      else np.nan,
            })

    return pd.DataFrame(all_records)


# ─────────────────────────────────────────────────────────────
# 5. Backtest summary statistics
# ─────────────────────────────────────────────────────────────

def ranker_backtest_summary(bt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate backtest results from run_stock_ranker_backtest().

    Returns a summary DataFrame indexed by sector with columns:
        n_picks, mean_forward_return, mean_benchmark_return,
        mean_excess_return, hit_rate, best_pick, worst_pick

    Args:
        bt_df : output of run_stock_ranker_backtest()

    Example:
        >>> summary = ranker_backtest_summary(bt_df)
        >>> print(summary.to_string())
    """
    if bt_df.empty:
        return pd.DataFrame()

    valid = bt_df.dropna(subset=["forward_return"])

    rows = []
    for sector in valid["sector"].unique():
        sec = valid[valid["sector"] == sector]
        n = len(sec)
        mean_fwd  = sec["forward_return"].mean()
        mean_bm   = sec["benchmark_return"].mean()
        mean_exc  = sec["excess_return"].mean()
        hit_rate  = (sec["forward_return"] > 0).mean()
        best      = sec.loc[sec["forward_return"].idxmax(), "ticker"] if n > 0 else ""
        worst     = sec.loc[sec["forward_return"].idxmin(), "ticker"] if n > 0 else ""
        rows.append({
            "sector":               sector,
            "n_picks":              n,
            "mean_forward_return":  round(mean_fwd, 4),
            "mean_benchmark_return": round(mean_bm, 4),
            "mean_excess_return":   round(mean_exc, 4),
            "hit_rate":             round(hit_rate, 3),
            "best_pick":            best,
            "worst_pick":           worst,
        })

    summary = pd.DataFrame(rows).set_index("sector")
    return summary.sort_values("mean_excess_return", ascending=False)


def overall_ranker_summary(bt_df: pd.DataFrame) -> dict[str, Any]:
    """
    Single-number overall summary of the ranker backtest.

    Returns dict with:
        n_picks, n_dates, mean_excess_return, hit_rate,
        pct_positive_excess, best_sector, worst_sector
    """
    if bt_df.empty:
        return {}

    valid = bt_df.dropna(subset=["forward_return"])
    sec_summary = ranker_backtest_summary(bt_df)

    return {
        "n_picks":              len(valid),
        "n_dates":              valid["date"].nunique(),
        "mean_excess_return":   round(valid["excess_return"].mean(), 4),
        "hit_rate":             round((valid["forward_return"] > 0).mean(), 3),
        "pct_positive_excess":  round((valid["excess_return"] > 0).mean(), 3),
        "best_sector":          sec_summary["mean_excess_return"].idxmax()
                                if not sec_summary.empty else "",
        "worst_sector":         sec_summary["mean_excess_return"].idxmin()
                                if not sec_summary.empty else "",
    }
