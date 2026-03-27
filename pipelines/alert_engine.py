"""
GEOSTOCKS — Alert Engine
=========================
Session 13 Phase E

Scans the latest data after each live pipeline run and fires alerts for:
  1. Sector direction flip (DOWN → UP or UP → DOWN vs. prior day)
  2. High-conviction pick (ensemble_confidence ≥ 0.75)
  3. VIX stress spike (daily % change ≥ 20%)
  4. GDELT military escalation (military_events_count > μ + 2σ over 30d)

Alerts are written to  data/final/alerts.json
Dashboard reads alerts.json on load and shows AlertBanner.

Usage
-----
    venv/bin/python -m pipelines.alert_engine          # standalone
    alert_engine.check_alerts()                        # called from live_pipeline
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

# ── Project root on sys.path ──────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd


# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED   = ROOT / "data" / "processed"
FINAL       = ROOT / "data" / "final"
ALERTS_JSON = FINAL / "alerts.json"
DASH_ALERTS = ROOT / "dashboard" / "public" / "alerts.json"

MACRO_PARQUET = PROCESSED / "macro.parquet"
AGG_PARQUET   = PROCESSED / "aggregated.parquet"
DASHBOARD_JSON = FINAL / "dashboard_data.json"

# Thresholds
VIX_SPIKE_PCT   = 0.20   # 20% single-day VIX increase
CONF_HIGH_CONV  = 0.75   # "high conviction" confidence threshold
MILITARY_SIGMA  = 2.0    # standard deviations above 30d mean for GDELT escalation alert


# ─────────────────────────────────────────────────────────────────────────────
# Individual alert checks
# ─────────────────────────────────────────────────────────────────────────────

def _check_sector_flips(dashboard_data: dict) -> list[dict]:
    """Compare latest_picks directions to previous briefing picks, fire on flip."""
    alerts = []
    picks = dashboard_data.get("latest_picks", [])
    briefings = dashboard_data.get("briefings", [])

    if len(briefings) < 2:
        return alerts  # need at least 2 briefings to detect a flip

    # Get sectors that were UP in the previous ranking
    # We use the backtest data to infer prior predictions when available
    current_sectors_up = set(p["sector"] for p in picks)

    # Compare to the previous day's dashboard picks (second-to-last briefing date)
    prior_date = sorted(b["date"] for b in briefings)[-2] if len(briefings) >= 2 else None
    if not prior_date:
        return alerts

    # Read prior state from backtest (sectors that were active picks that date)
    backtest = dashboard_data.get("backtest", [])
    if not backtest:
        return alerts

    prior_bt = [r for r in backtest if str(r.get("date", ""))[:10] == prior_date]
    prior_sectors_up = set(r["sector"] for r in prior_bt)

    newly_up   = current_sectors_up - prior_sectors_up
    newly_down = prior_sectors_up - current_sectors_up

    for sec in newly_up:
        alerts.append({
            "id":       f"flip_up_{sec}_{date.today()}",
            "type":     "sector_flip",
            "severity": "info",
            "icon":     "📈",
            "title":    f"{sec.title()} sector flipped UP",
            "message":  f"{sec.title()} sector is now predicted UP — check Predictions tab for new picks.",
            "sector":   sec,
            "created_at": str(datetime.now(timezone.utc).isoformat()),
        })

    for sec in newly_down:
        alerts.append({
            "id":       f"flip_down_{sec}_{date.today()}",
            "type":     "sector_flip",
            "severity": "warning",
            "icon":     "📉",
            "title":    f"{sec.title()} sector flipped DOWN",
            "message":  f"{sec.title()} was previously UP but is now predicted DOWN. Consider reducing exposure.",
            "sector":   sec,
            "created_at": str(datetime.now(timezone.utc).isoformat()),
        })

    return alerts


def _check_high_conviction(dashboard_data: dict) -> list[dict]:
    """Fire alert if any pick has ensemble_confidence ≥ 0.75."""
    alerts = []
    for p in dashboard_data.get("latest_picks", []):
        conf = p.get("ensemble_confidence", 0)
        if conf >= CONF_HIGH_CONV:
            alerts.append({
                "id":       f"high_conv_{p['ticker']}_{date.today()}",
                "type":     "high_conviction",
                "severity": "success",
                "icon":     "🎯",
                "title":    f"High-conviction pick: {p['ticker']}",
                "message":  f"{p['ticker']} ({p['sector']}) — model confidence {conf*100:.1f}%. Composite score {p['composite_score']:.3f}.",
                "sector":   p["sector"],
                "ticker":   p["ticker"],
                "confidence": conf,
                "created_at": str(datetime.now(timezone.utc).isoformat()),
            })
    return alerts


def _check_vix_spike() -> list[dict]:
    """Fire if the latest VIX daily return is ≥ 20% (market stress event)."""
    alerts = []
    if not MACRO_PARQUET.exists():
        return alerts

    try:
        macro = pd.read_parquet(MACRO_PARQUET, columns=["date", "vix"])
        macro["date"] = pd.to_datetime(macro["date"])
        macro = macro.dropna(subset=["vix"]).sort_values("date")

        if len(macro) < 2:
            return alerts

        last_row   = macro.iloc[-1]
        prev_row   = macro.iloc[-2]
        vix_change = (last_row["vix"] - prev_row["vix"]) / (prev_row["vix"] + 1e-8)

        if vix_change >= VIX_SPIKE_PCT:
            alerts.append({
                "id":       f"vix_spike_{date.today()}",
                "type":     "vix_spike",
                "severity": "danger",
                "icon":     "🚨",
                "title":    f"VIX spike +{vix_change*100:.1f}%",
                "message":  f"VIX jumped from {prev_row['vix']:.1f} to {last_row['vix']:.1f} — market stress event. Model predictions may be less reliable.",
                "vix_level": float(last_row["vix"]),
                "vix_change_pct": round(vix_change * 100, 1),
                "created_at": str(datetime.now(timezone.utc).isoformat()),
            })
    except Exception:
        pass

    return alerts


def _check_gdelt_escalation() -> list[dict]:
    """Fire if GDELT military_events_count is > μ + 2σ over trailing 30 days."""
    alerts = []
    if not AGG_PARQUET.exists():
        return alerts

    try:
        agg = pd.read_parquet(AGG_PARQUET)
        agg["date"] = pd.to_datetime(agg["date"])

        mil_col = next((c for c in agg.columns if "military" in c.lower() and "count" in c.lower()), None)
        if mil_col is None:
            return alerts

        agg = agg[["date", mil_col]].dropna().sort_values("date")
        if len(agg) < 5:
            return alerts

        last_val = float(agg.iloc[-1][mil_col])
        window   = agg.iloc[-31:-1][mil_col]  # 30-day trailing (exclude today)
        mu, sigma = float(window.mean()), float(window.std())

        if sigma > 0 and (last_val - mu) / sigma >= MILITARY_SIGMA:
            z = (last_val - mu) / sigma
            alerts.append({
                "id":       f"gdelt_military_{date.today()}",
                "type":     "gdelt_escalation",
                "severity": "warning",
                "icon":     "⚔️",
                "title":    f"Military escalation spike ({z:.1f}σ above mean)",
                "message":  f"GDELT military event volume is {z:.1f} standard deviations above the 30-day average. Geopolitical risk elevated.",
                "z_score":  round(z, 2),
                "value":    round(last_val, 1),
                "mean_30d": round(mu, 1),
                "created_at": str(datetime.now(timezone.utc).isoformat()),
            })
    except Exception:
        pass

    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# Main check function
# ─────────────────────────────────────────────────────────────────────────────

def check_alerts(max_age_days: int = 3) -> list[dict[str, Any]]:
    """
    Run all alert checks and write results to alerts.json.

    Returns list of active (non-dismissed) alerts.
    """
    if not DASHBOARD_JSON.exists():
        print("  [alert] dashboard_data.json not found — skipping")
        return []

    with open(DASHBOARD_JSON) as f:
        dashboard_data = json.load(f)

    new_alerts: list[dict] = []
    new_alerts += _check_sector_flips(dashboard_data)
    new_alerts += _check_high_conviction(dashboard_data)
    new_alerts += _check_vix_spike()
    new_alerts += _check_gdelt_escalation()

    # Load existing alerts to merge (preserve dismissed state)
    existing: list[dict] = []
    if ALERTS_JSON.exists():
        try:
            existing = json.load(open(ALERTS_JSON))
        except Exception:
            existing = []

    dismissed_ids = {a["id"] for a in existing if a.get("dismissed", False)}

    # Merge: new alerts replace old ones with same id; keep recent non-dismissed
    merged: dict[str, dict] = {}
    for a in existing:
        if not a.get("dismissed", False):
            merged[a["id"]] = a
    for a in new_alerts:
        if a["id"] not in dismissed_ids:
            merged[a["id"]] = a  # upsert

    # Prune alerts older than max_age_days
    cutoff = pd.Timestamp.now("UTC") - pd.Timedelta(days=max_age_days)
    active = []
    for a in merged.values():
        try:
            created = pd.Timestamp(a.get("created_at", "2000-01-01"))
            if created.tzinfo is None:
                created = created.tz_localize("UTC")
            if created >= cutoff:
                active.append(a)
        except Exception:
            active.append(a)  # keep if unparseable date

    # Sort by severity: danger > warning > success > info
    sev_order = {"danger": 0, "warning": 1, "success": 2, "info": 3}
    active.sort(key=lambda a: sev_order.get(a.get("severity", "info"), 3))

    # Save
    FINAL.mkdir(parents=True, exist_ok=True)
    with open(ALERTS_JSON, "w") as f:
        json.dump(active, f, indent=2)
    DASH_ALERTS.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(ALERTS_JSON, DASH_ALERTS)

    print(f"  ✓ Alerts: {len(active)} active ({sum(1 for a in active if a['severity']=='danger')} danger, {sum(1 for a in active if a['severity']=='warning')} warning, {sum(1 for a in active if a.get('type')=='high_conviction')} high-conviction)")
    return active


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    alerts = check_alerts()
    if alerts:
        print(f"\n{len(alerts)} alert(s):")
        for a in alerts:
            print(f"  [{a['severity'].upper()}] {a['icon']} {a['title']}")
            print(f"    {a['message']}")
    else:
        print("No active alerts.")
