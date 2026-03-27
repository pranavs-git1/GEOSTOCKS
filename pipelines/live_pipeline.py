"""
GEOSTOCKS — Live Data Pipeline
================================
Session 13 Phase A

Incrementally refreshes all data sources for the last N days and
generates today's live predictions without needing forward returns.

Usage
-----
    # From project root (activates via sys.path):
    venv/bin/python -m pipelines.live_pipeline

    # With explicit lookback (default 14 days):
    venv/bin/python -m pipelines.live_pipeline --days 14

Steps executed
--------------
1. yFinance  — refresh market prices (last 30d for rolling features)
2. FRED      — refresh macro indicators
3. Guardian  — refresh news articles (last N+7 days for rolling windows)
4. GDELT     — refresh events (last N+14 days)
5. Feature engineering — incremental append to aggregated.parquet
6. generate_rankings(TODAY) — live picks, no forward returns needed
7. LLM briefing for today
8. Export dashboard_data.json → dashboard/public/
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Project root must be on sys.path BEFORE importing local modules ───────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ruff: noqa: E402  (imports after sys.path manipulation — required)
import pandas as pd
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

# Patch config END_DATE to today BEFORE other imports read the constants
import config.settings as _settings  # noqa: E402

_settings.END_DATE = date.today()
_settings.DEV_END_DATE = date.today()
_settings.FULL_END_DATE = date.today()

from pipelines.market_pipeline import build_market_table
from pipelines.macro_pipeline import build_macro_table
from pipelines.news_pipeline import build_news_table
from pipelines.feature_engineering import (
    build_aggregated_table,
    build_training_dataset,
)
from models.stock_ranker import generate_rankings
from utils.llm_utils import generate_daily_briefing, extract_risk_from_briefing
from pipelines.alert_engine import check_alerts

import os as _os
_ALPACA_KEY = _os.getenv("ALPACA_API_KEY", "")
_PAPER_AVAILABLE = bool(_ALPACA_KEY)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED      = ROOT / "data" / "processed"
FINAL          = ROOT / "data" / "final"
DASHBOARD_JSON = ROOT / "dashboard" / "public" / "dashboard_data.json"
MODELS_DIR     = ROOT / "models"

MARKET_PARQUET      = PROCESSED / "market.parquet"
MACRO_PARQUET       = PROCESSED / "macro.parquet"
NEWS_PARQUET        = PROCESSED / "news.parquet"
AGGREGATED_PARQUET  = PROCESSED / "aggregated.parquet"
TRAINING_PARQUET    = FINAL / "training_dataset.parquet"
BACKTEST_PARQUET    = FINAL / "ranker_backtest.parquet"


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load all saved ensemble models
# ─────────────────────────────────────────────────────────────────────────────

def _load_ensembles() -> dict:
    ensembles: dict = {}
    for pkl in MODELS_DIR.glob("*.pkl"):
        name = pkl.stem  # e.g. defense_7d_direction
        try:
            obj = pickle.load(open(pkl, "rb"))
            if hasattr(obj, "predict_proba"):
                key = name.replace("_direction", "_ensemble")
                ensembles[key] = obj
        except Exception as e:
            print(f"  [warn] could not load {pkl.name}: {e}")
    return ensembles


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Refresh market data
# ─────────────────────────────────────────────────────────────────────────────

def refresh_market() -> pd.DataFrame:
    print("\n[1/7] Refreshing market data (yFinance)...")
    df = build_market_table(end_date=date.today(), force=True)
    last = pd.to_datetime(df["date"]).max()
    print(f"  ✓ market.parquet  rows={len(df):,}  last_date={last.date()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Refresh macro data
# ─────────────────────────────────────────────────────────────────────────────

def refresh_macro() -> pd.DataFrame:
    print("\n[2/7] Refreshing macro data (FRED)...")
    df = build_macro_table(end_date=date.today(), force=True)
    last = pd.to_datetime(df["date"]).max()
    print(f"  ✓ macro.parquet   rows={len(df):,}  last_date={last.date()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Refresh news (last 21 days)
# ─────────────────────────────────────────────────────────────────────────────

def refresh_news(lookback_days: int) -> pd.DataFrame:
    print(f"\n[3/7] Refreshing Guardian news (last {lookback_days + 14} days)...")
    news_start = date.today() - timedelta(days=lookback_days + 14)
    news_end   = date.today()

    # news.parquet uses "publish_date" as the date column
    DATE_COL = "publish_date"

    # Load existing and check what we already have
    existing = pd.DataFrame()
    already_have_until = None
    if NEWS_PARQUET.exists():
        existing = pd.read_parquet(NEWS_PARQUET)
        # handle both "publish_date" and legacy "date" column names
        if DATE_COL not in existing.columns and "date" in existing.columns:
            existing = existing.rename(columns={"date": DATE_COL})
        if DATE_COL in existing.columns:
            existing[DATE_COL] = pd.to_datetime(existing[DATE_COL]).dt.date
            already_have_until = existing[DATE_COL].max()
            if already_have_until >= news_end - timedelta(days=1):
                print(f"  ✓ news already up-to-date (last={already_have_until})")
                return existing

    # Incremental fetch for missing dates only
    fetch_from = (
        already_have_until + timedelta(days=1)
        if already_have_until is not None else news_start
    )
    print(f"  Fetching {fetch_from} → {news_end}...")

    new_df = build_news_table(
        from_date=fetch_from,
        to_date=news_end,
        output_path=None,   # don't save yet — we merge manually
        force=True,
    )

    if not existing.empty and new_df is not None and not new_df.empty:
        combined = pd.concat([existing, new_df], ignore_index=True)
        id_col = "article_id" if "article_id" in combined.columns else None
        combined = combined.drop_duplicates(subset=[id_col] if id_col else None)
        combined.to_parquet(NEWS_PARQUET, index=False)
        df = combined
    elif new_df is not None and not new_df.empty:
        new_df.to_parquet(NEWS_PARQUET, index=False)
        df = new_df
    else:
        print("  [warn] No new articles fetched — using existing")
        df = existing if not existing.empty else pd.DataFrame()

    if not df.empty and DATE_COL in df.columns:
        last = pd.to_datetime(df[DATE_COL]).max()
        print(f"  ✓ news.parquet    rows={len(df):,}  last_date={pd.Timestamp(last).date() if hasattr(last,'date') else last}")
    else:
        print(f"  ✓ news.parquet    rows={len(df):,}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Refresh GDELT (lightweight: last 14 days only)
# ─────────────────────────────────────────────────────────────────────────────

def refresh_gdelt(lookback_days: int) -> pd.DataFrame:
    print(f"\n[4/7] Refreshing GDELT events (last {lookback_days + 14} days)...")
    from pipelines.gdelt_pipeline import get_export_file_urls, download_file, parse_zip_file, clean_events

    gdelt_start = date.today() - timedelta(days=lookback_days + 14)
    gdelt_end   = date.today()

    # Load existing events
    events_path = PROCESSED / "events.parquet"
    existing    = pd.DataFrame()
    if events_path.exists():
        existing = pd.read_parquet(events_path, columns=["date", "EventCode", "GoldsteinScale", "AvgTone", "NumMentions", "Actor1CountryCode", "Actor2CountryCode", "ActionGeo_CountryCode", "IsRootEvent", "event_type", "region"])
        existing["date"] = pd.to_datetime(existing["date"]).dt.date
        already_have_until = existing["date"].max()
        print(f"  Existing events through {already_have_until}")
        if already_have_until >= gdelt_end - timedelta(days=1):
            print("  ✓ GDELT already up-to-date")
            return existing

    # Fetch incremental file list
    fetch_from = (
        already_have_until + timedelta(days=1)
        if not existing.empty else gdelt_start
    )
    urls = get_export_file_urls(fetch_from, gdelt_end)
    print(f"  Fetching {len(urls)} GDELT files ({fetch_from} → {gdelt_end})...")

    import tempfile
    from concurrent.futures import ThreadPoolExecutor, as_completed

    new_frames = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        def _fetch_and_parse(url: str):
            p = download_file(url, tmp_path)
            if p is None:
                return None
            df = parse_zip_file(p)
            if df is None or df.empty:
                return None
            return clean_events(df, fetch_from, gdelt_end)

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_fetch_and_parse, u): u for u in urls}
            for i, fut in enumerate(as_completed(futs), 1):
                result = fut.result()
                if result is not None and not result.empty:
                    new_frames.append(result)
                if i % 200 == 0:
                    print(f"    {i}/{len(urls)} files processed...")

    if not new_frames:
        print("  [warn] No new GDELT data fetched — using existing")
        return existing

    new_events = pd.concat(new_frames, ignore_index=True)
    print(f"  New events: {len(new_events):,} rows")

    if not existing.empty:
        # Only keep full columns from both
        common_cols = list(set(existing.columns) & set(new_events.columns))
        combined = pd.concat([existing[common_cols], new_events[common_cols]], ignore_index=True)
        combined = combined.drop_duplicates()
    else:
        combined = new_events

    combined.to_parquet(events_path, index=False)
    print(f"  ✓ events.parquet  rows={len(combined):,}")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Rebuild aggregated + training features
# ─────────────────────────────────────────────────────────────────────────────

def rebuild_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n[5/7] Rebuilding feature tables...")
    agg = build_aggregated_table(force=True)
    training = build_training_dataset(force=True)
    print(f"  ✓ aggregated.parquet       {agg.shape[0]}×{agg.shape[1]}")
    print(f"  ✓ training_dataset.parquet {training.shape[0]}×{training.shape[1]}")
    return agg, training


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Generate live rankings for today
# ─────────────────────────────────────────────────────────────────────────────

def generate_live_rankings(
    market_df: pd.DataFrame,
    training_df: pd.DataFrame,
    today: date,
) -> tuple[pd.DataFrame, dict]:
    """Returns (ranked_df, all_sector_scores).

    all_sector_scores maps sector -> {confidence, direction, top_tickers} for ALL
    5 sectors regardless of whether they cleared the threshold, so the UI can show
    every sector even when only defense fires today.
    """
    print(f"\n[6/7] Generating live rankings for {today}...")
    ensembles = _load_ensembles()
    print(f"  Loaded {len(ensembles)} ensemble models")

    # First: compute raw scores for ALL sectors at threshold=0 (just to get confidence)
    ALL_SECTORS = ["airlines", "banking", "defense", "energy", "semiconductors"]
    all_sector_scores: dict = {}
    ranked_all = generate_rankings(
        ensembles=ensembles,
        market_df=market_df,
        training_df=training_df,
        date=today,
        horizon=7,
        n_top=5,
        min_confidence=0.0,   # get everything
    )
    if not ranked_all.empty:
        for sec in ALL_SECTORS:
            grp = ranked_all[ranked_all["sector"] == sec]
            if grp.empty:
                all_sector_scores[sec] = {"confidence": 0.0, "direction": "DOWN", "top_tickers": []}
            else:
                conf = float(grp["ensemble_confidence"].iloc[0])
                # direction: UP if conf >= 0.45 else DOWN
                direction = "UP" if conf >= 0.45 else "DOWN"
                all_sector_scores[sec] = {
                    "confidence": round(conf, 6),
                    "direction": direction,
                    "top_tickers": list(grp["ticker"].head(5)),
                    "avg_excess_return": round(float(grp["excess_return"].mean()), 6) if "excess_return" in grp.columns else 0.0,
                }
    else:
        for sec in ALL_SECTORS:
            all_sector_scores[sec] = {"confidence": 0.0, "direction": "DOWN", "top_tickers": []}

    # Now get the actual threshold-filtered picks for trading signals
    for threshold in [0.52, 0.50, 0.48, 0.45]:
        ranked = generate_rankings(
            ensembles=ensembles,
            market_df=market_df,
            training_df=training_df,
            date=today,
            horizon=7,
            n_top=5,
            min_confidence=threshold,
        )
        if not ranked.empty:
            print(f"  ✓ {len(ranked)} picks across {ranked['sector'].nunique()} sectors (threshold={threshold})")
            for sec in ranked["sector"].unique():
                grp = ranked[ranked["sector"] == sec]
                print(f"    {sec}: {list(grp['ticker'])}  conf={grp['ensemble_confidence'].iloc[0]:.3f}")
            return ranked, all_sector_scores
        print(f"  No picks at threshold={threshold}, lowering...")

    print("  [warn] No picks generated for any threshold — returning empty")
    return pd.DataFrame(), all_sector_scores


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Generate today's LLM briefing
# ─────────────────────────────────────────────────────────────────────────────

def generate_today_briefing(agg_df: pd.DataFrame, today: date) -> dict:
    print(f"\n[7/7] Generating LLM briefing for {today}...")
    agg_df["date"] = pd.to_datetime(agg_df["date"])
    today_ts = pd.Timestamp(today)

    # Get closest row to today
    row = agg_df[agg_df["date"] <= today_ts].sort_values("date").tail(1)
    if row.empty:
        row = agg_df.sort_values("date").tail(1)

    features = row.iloc[0].to_dict()
    features = {k: float(v) if hasattr(v, "item") else v for k, v in features.items()}

    try:
        briefing_text = generate_daily_briefing(features)
        risk_info = extract_risk_from_briefing(briefing_text)
        print(f"  ✓ Briefing generated ({len(briefing_text)} chars)  Risk: {risk_info.get('risk_level','?')}")
        return {
            "date": str(today),
            "briefing": briefing_text,
            "risk_level": risk_info.get("risk_level", "Moderate"),
            "risk_reason": risk_info.get("risk_reason", ""),
        }
    except Exception as e:
        print(f"  [warn] LLM briefing failed: {e}")
        return {
            "date": str(today),
            "briefing": "Briefing unavailable — LLM call failed.",
            "risk_level": "Moderate",
            "risk_reason": "Could not generate briefing.",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Assemble and export dashboard_data.json
# ─────────────────────────────────────────────────────────────────────────────

def export_dashboard_json(
    ranked_df: pd.DataFrame,
    today_briefing: dict,
    today: date,
    all_sector_scores: dict | None = None,
) -> None:
    print("\n[export] Building dashboard_data.json...")

    # Load existing dashboard data for backtest + model_results (don't regenerate those)
    existing_data: dict = {}
    if DASHBOARD_JSON.exists():
        with open(DASHBOARD_JSON) as f:
            existing_data = json.load(f)

    # Build latest_picks from live rankings
    latest_picks = []
    if not ranked_df.empty:
        for _, r in ranked_df.iterrows():
            latest_picks.append({
                "ticker": r["ticker"],
                "sector": r["sector"],
                "composite_score": round(float(r["composite_score"]), 6),
                "ensemble_confidence": round(float(r["ensemble_confidence"]), 6),
                "return_3d": round(float(r.get("return_3d", 0)), 6),
                "return_7d": round(float(r.get("return_7d", 0)), 6),
                "forward_return": None,
                "benchmark_return": None,
                "excess_return": round(float(r.get("return_7d", 0)), 6),
                "shap_drivers": r.get("shap_drivers", []),
            })
    else:
        # Fall back to existing picks if ranking failed
        latest_picks = existing_data.get("latest_picks", [])
        print("  [warn] Using existing picks (live ranking empty)")

    # Update briefings list — prepend today's briefing
    briefings = existing_data.get("briefings", [])
    # Remove any existing entry for today to avoid duplicates
    briefings = [b for b in briefings if b.get("date") != str(today)]
    briefings.append(today_briefing)
    # Keep last 30 briefings, sorted by date
    briefings = sorted(briefings, key=lambda b: b["date"])[-30:]

    dashboard_data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "latest_ranking_date": str(today),
        "is_live_prediction": True,
        "briefings": briefings,
        "latest_picks": latest_picks,
        "all_sector_scores": all_sector_scores or existing_data.get("all_sector_scores", {}),
        "backtest": existing_data.get("backtest", []),
        "model_results": existing_data.get("model_results", []),
        "calibration": existing_data.get("calibration", []),
    }

    # Save to data/final
    FINAL.mkdir(parents=True, exist_ok=True)
    final_path = FINAL / "dashboard_data.json"
    with open(final_path, "w") as f:
        json.dump(dashboard_data, f, indent=2, default=str)

    # Copy to dashboard/public
    DASHBOARD_JSON.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(final_path, DASHBOARD_JSON)

    n_sectors = len(set(p["sector"] for p in latest_picks)) if latest_picks else 0
    print(f"  ✓ dashboard_data.json — {len(latest_picks)} picks, {n_sectors} sectors, {len(briefings)} briefings")
    print(f"  ✓ Copied to {DASHBOARD_JSON}")


# ─────────────────────────────────────────────────────────────────────────────
# Main orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_live_pipeline(lookback_days: int = 14, skip_gdelt: bool = False) -> None:
    today = date.today()
    print(f"\n{'='*60}")
    print(f"  GEOSTOCKS Live Pipeline — {today}")
    print(f"  Lookback: {lookback_days} days")
    print(f"{'='*60}")

    # 1. Market
    market_df = refresh_market()

    # 2. Macro
    refresh_macro()

    # 3. News
    refresh_news(lookback_days)

    # 4. GDELT (optional — can be slow for large lookbacks)
    if not skip_gdelt:
        refresh_gdelt(lookback_days)
    else:
        print("\n[4/7] Skipping GDELT refresh (--skip-gdelt flag set)")

    # 5. Features
    agg_df, training_df = rebuild_features()

    # 6. Live rankings
    ranked_df, all_sector_scores = generate_live_rankings(market_df, training_df, today)

    # 7. Briefing
    today_briefing = generate_today_briefing(agg_df, today)

    # 8. Export
    export_dashboard_json(ranked_df, today_briefing, today, all_sector_scores)

    # 9. Alerts
    print("\n[alerts] Scanning for alerts...")
    check_alerts()

    # 10. Paper trading cycle (only if Alpaca keys are present)
    if _PAPER_AVAILABLE:
        print("\n[10/10] Running paper trading cycle...")
        try:
            from pipelines.paper_trader import run_paper_trading_cycle
            snap = run_paper_trading_cycle(verbose=False)
            n_open = len(snap.get("open_positions", []))
            n_closed = len(snap.get("closed_trades", []))
            print(f"  ✓ Paper trading — {n_open} open, {n_closed} closed")
        except Exception as e:
            print(f"  [warn] Paper trading error: {e}")
    else:
        print("\n[10/10] Skipping paper trading (ALPACA_API_KEY not set)")

    print(f"\n{'='*60}")
    print(f"  ✅ Live pipeline complete — {today}")
    print(f"     Picks: {len(ranked_df)} | Sectors: {ranked_df['sector'].nunique() if not ranked_df.empty else 0}")
    print(f"     Risk: {today_briefing['risk_level']}")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GEOSTOCKS Live Pipeline")
    parser.add_argument("--days", type=int, default=14, help="Lookback window in days (default: 14)")
    parser.add_argument("--skip-gdelt", action="store_true", help="Skip GDELT refresh (faster, uses existing events)")
    args = parser.parse_args()

    run_live_pipeline(lookback_days=args.days, skip_gdelt=args.skip_gdelt)
