"""
GEOSTOCKS — Paper Trading Integration (Phase D)
Uses Alpaca Paper Trading API (free, no real money).

Workflow:
  1. On each live pipeline refresh, submit market orders for top-3 picks
  2. Track positions: entry price, current price, unrealized P&L
  3. Auto-close positions after 7 calendar days
  4. Log all trades to data/final/paper_trades.csv
  5. Export portfolio snapshot to data/final/portfolio.json
     + dashboard/public/portfolio.json
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_FINAL = ROOT / "data" / "final"
DASHBOARD_PUBLIC = ROOT / "dashboard" / "public"
TRADES_CSV = DATA_FINAL / "paper_trades.csv"
PORTFOLIO_JSON = DATA_FINAL / "portfolio.json"
PORTFOLIO_PUBLIC = DASHBOARD_PUBLIC / "portfolio.json"
DASHBOARD_JSON = DASHBOARD_PUBLIC / "dashboard_data.json"

DATA_FINAL.mkdir(parents=True, exist_ok=True)
DASHBOARD_PUBLIC.mkdir(parents=True, exist_ok=True)

# ─── Alpaca credentials ───────────────────────────────────────────────────────
ALPACA_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

HOLD_DAYS = 7          # auto-close after this many calendar days
TOP_N_PICKS = 3        # how many picks to submit per refresh
ORDER_NOTIONAL = 500   # USD notional per pick (fractional shares)


def _get_trading_client():
    """Return an Alpaca TradingClient (paper mode)."""
    try:
        from alpaca.trading.client import TradingClient
        return TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=True)
    except ImportError:
        raise RuntimeError("alpaca-py not installed — run: pip install alpaca-py")


def _get_data_client():
    """Return an Alpaca StockHistoricalDataClient."""
    try:
        from alpaca.data import StockHistoricalDataClient
        return StockHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
    except ImportError:
        raise RuntimeError("alpaca-py not installed — run: pip install alpaca-py")


# ─── Trade log helpers ────────────────────────────────────────────────────────

def _load_trades() -> pd.DataFrame:
    """Load paper trades log (or return empty DataFrame)."""
    if TRADES_CSV.exists():
        df = pd.read_csv(TRADES_CSV, parse_dates=["open_date"])
        return df
    cols = [
        "order_id", "ticker", "sector", "open_date", "close_date",
        "entry_price", "close_price", "qty", "notional",
        "pnl_pct", "pnl_usd", "status",  # open | closed | error
    ]
    return pd.DataFrame(columns=cols)


def _save_trades(df: pd.DataFrame) -> None:
    df.to_csv(TRADES_CSV, index=False)


# ─── Step 1 — Submit orders for today's top picks ─────────────────────────────

def submit_top_picks() -> list[dict[str, Any]]:
    """
    Read latest dashboard_data.json, take top-N live picks, and submit
    fractional market orders via Alpaca Paper Trading.
    Returns list of submitted trade dicts.
    """
    if not ALPACA_KEY or not ALPACA_SECRET:
        logger.warning("Alpaca keys not set — skipping paper trading")
        return []

    if not DASHBOARD_JSON.exists():
        logger.warning("dashboard_data.json not found — run live pipeline first")
        return []

    with open(DASHBOARD_JSON) as f:
        dashboard = json.load(f)

    picks = dashboard.get("latest_picks", [])
    if not picks:
        logger.warning("No picks in dashboard_data.json")
        return []

    # Only live predictions (not historical backtest rows)
    if not dashboard.get("is_live_prediction", False):
        logger.info("Dashboard data is backtest — not submitting orders")
        return []

    # Sort by composite_score descending, take top N
    picks_sorted = sorted(picks, key=lambda p: p.get("composite_score", 0), reverse=True)
    top_picks = picks_sorted[:TOP_N_PICKS]

    try:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        client = _get_trading_client()
    except Exception as e:
        logger.error("Cannot connect to Alpaca: %s", e)
        return []

    # Check if market is open (don't queue pre/post market orders as market orders)
    try:
        clock = client.get_clock()
        if not clock.is_open:
            logger.info("Market is closed — orders will queue for next open")
    except Exception:
        pass

    trades_df = _load_trades()
    submitted = []
    today_str = date.today().isoformat()

    for pick in top_picks:
        ticker = pick["ticker"]

        # Skip if already have an open position for this ticker today
        if not trades_df.empty:
            already_open = trades_df[
                (trades_df["ticker"] == ticker) &
                (trades_df["status"] == "open")
            ]
            if not already_open.empty:
                logger.info("Already have open position for %s — skipping", ticker)
                continue

        try:
            req = MarketOrderRequest(
                symbol=ticker,
                notional=ORDER_NOTIONAL,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            )
            order = client.submit_order(req)
            logger.info("✓ Order submitted: %s %s $%s (id=%s)", OrderSide.BUY, ticker, ORDER_NOTIONAL, order.id)

            new_row = {
                "order_id": str(order.id),
                "ticker": ticker,
                "sector": pick.get("sector", ""),
                "open_date": today_str,
                "close_date": None,
                "entry_price": None,   # filled when order is confirmed
                "close_price": None,
                "qty": None,
                "notional": ORDER_NOTIONAL,
                "pnl_pct": None,
                "pnl_usd": None,
                "status": "open",
            }
            trades_df = pd.concat([trades_df, pd.DataFrame([new_row])], ignore_index=True)
            submitted.append(new_row)

        except Exception as e:
            err_msg = str(e)
            logger.error("Order failed for %s: %s", ticker, err_msg)
            new_row = {
                "order_id": "",
                "ticker": ticker,
                "sector": pick.get("sector", ""),
                "open_date": today_str,
                "close_date": today_str,
                "entry_price": None,
                "close_price": None,
                "qty": None,
                "notional": ORDER_NOTIONAL,
                "pnl_pct": None,
                "pnl_usd": None,
                "status": f"error: {err_msg[:80]}",
            }
            trades_df = pd.concat([trades_df, pd.DataFrame([new_row])], ignore_index=True)

    _save_trades(trades_df)
    return submitted


# ─── Step 2 — Update entry prices from filled orders ─────────────────────────

def sync_open_orders() -> None:
    """
    For open orders with no entry_price, fetch fill price from Alpaca
    and update the trades log.
    """
    if not ALPACA_KEY or not ALPACA_SECRET:
        return

    trades_df = _load_trades()
    if trades_df.empty:
        return

    needs_fill = trades_df[
        (trades_df["status"] == "open") &
        (trades_df["entry_price"].isna()) &
        (trades_df["order_id"].notna()) &
        (trades_df["order_id"] != "")
    ]
    if needs_fill.empty:
        return

    try:
        client = _get_trading_client()
    except Exception as e:
        logger.error("Cannot connect to Alpaca: %s", e)
        return

    for idx, row in needs_fill.iterrows():
        try:
            order = client.get_order_by_id(row["order_id"])
            if order.filled_avg_price and order.filled_qty:
                trades_df.at[idx, "entry_price"] = float(order.filled_avg_price)
                trades_df.at[idx, "qty"] = float(order.filled_qty)
                logger.info("✓ Filled: %s @ $%.2f × %s shares", row["ticker"],
                            float(order.filled_avg_price), float(order.filled_qty))
        except Exception as e:
            logger.warning("Could not fetch fill for order %s: %s", row["order_id"], e)

    _save_trades(trades_df)


# ─── Step 3 — Auto-close positions older than HOLD_DAYS ──────────────────────

def close_expired_positions() -> list[str]:
    """
    Find positions open for >= HOLD_DAYS calendar days and submit market
    sell orders to close them.  Returns list of closed tickers.
    """
    if not ALPACA_KEY or not ALPACA_SECRET:
        return []

    trades_df = _load_trades()
    if trades_df.empty:
        return []

    cutoff = date.today() - timedelta(days=HOLD_DAYS)
    open_mask = trades_df["status"] == "open"
    open_trades = trades_df[open_mask].copy()
    if open_trades.empty:
        return []

    expired = open_trades[pd.to_datetime(open_trades["open_date"]).dt.date <= cutoff]
    if expired.empty:
        return []

    try:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        client = _get_trading_client()
    except Exception as e:
        logger.error("Cannot connect to Alpaca: %s", e)
        return []

    closed = []
    for idx, row in expired.iterrows():
        try:
            # Get current position qty
            try:
                position = client.get_open_position(row["ticker"])
                qty = float(position.qty)
                current_price = float(position.current_price)
            except Exception:
                # Position may already be closed or not exist
                trades_df.at[idx, "status"] = "closed"
                trades_df.at[idx, "close_date"] = date.today().isoformat()
                closed.append(row["ticker"])
                continue

            req = MarketOrderRequest(
                symbol=row["ticker"],
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            client.submit_order(req)

            entry = row.get("entry_price") or current_price
            pnl_pct = (current_price - entry) / entry * 100 if entry else 0.0
            pnl_usd = (current_price - entry) * qty if entry else 0.0

            trades_df.at[idx, "close_date"] = date.today().isoformat()
            trades_df.at[idx, "close_price"] = current_price
            trades_df.at[idx, "pnl_pct"] = round(pnl_pct, 4)
            trades_df.at[idx, "pnl_usd"] = round(pnl_usd, 2)
            trades_df.at[idx, "status"] = "closed"
            closed.append(row["ticker"])
            logger.info("✓ Closed: %s @ $%.2f (P&L %.2f%%)", row["ticker"], current_price, pnl_pct)

        except Exception as e:
            logger.error("Failed to close %s: %s", row["ticker"], e)

    _save_trades(trades_df)
    return closed


# ─── Step 4 — Build portfolio snapshot ────────────────────────────────────────

def build_portfolio_snapshot() -> dict[str, Any]:
    """
    Fetch live portfolio state from Alpaca + merge with local trade log.
    Returns a portfolio dict and writes to portfolio.json.
    """
    trades_df = _load_trades()
    snapshot: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "account": None,
        "open_positions": [],
        "pending_orders": [],
        "closed_trades": [],
        "summary": {},
    }

    # ── Closed trades ──────────────────────────────────────────────────────────
    closed = trades_df[trades_df["status"] == "closed"].copy()
    if not closed.empty:
        closed_records = []
        for _, r in closed.iterrows():
            closed_records.append({
                "ticker": r["ticker"],
                "sector": r["sector"],
                "open_date": str(r["open_date"])[:10],
                "close_date": str(r["close_date"])[:10] if pd.notna(r["close_date"]) else None,
                "entry_price": round(float(r["entry_price"]), 2) if pd.notna(r["entry_price"]) else None,
                "close_price": round(float(r["close_price"]), 2) if pd.notna(r["close_price"]) else None,
                "qty": round(float(r["qty"]), 4) if pd.notna(r["qty"]) else None,
                "pnl_pct": round(float(r["pnl_pct"]), 4) if pd.notna(r["pnl_pct"]) else None,
                "pnl_usd": round(float(r["pnl_usd"]), 2) if pd.notna(r["pnl_usd"]) else None,
                "won": bool(float(r["pnl_pct"]) > 0) if pd.notna(r["pnl_pct"]) else None,
            })
        snapshot["closed_trades"] = closed_records

    # ── Live account + positions from Alpaca ──────────────────────────────────
    if not ALPACA_KEY or not ALPACA_SECRET:
        logger.warning("Alpaca keys not set — portfolio will only show local trade log")
        _write_portfolio(snapshot)
        return snapshot

    try:
        client = _get_trading_client()

        # Account info
        account = client.get_account()
        portfolio_value = float(account.portfolio_value)
        cash = float(account.cash)
        equity = float(account.equity)
        last_equity = float(account.last_equity or equity)
        unrealized_pl = equity - last_equity
        unrealized_plpc = (unrealized_pl / last_equity * 100) if last_equity else 0.0

        snapshot["account"] = {
            "portfolio_value": round(portfolio_value, 2),
            "cash": round(cash, 2),
            "equity": round(equity, 2),
            "buying_power": round(float(account.buying_power), 2),
            "unrealized_pl": round(unrealized_pl, 2),
            "unrealized_plpc": round(unrealized_plpc, 4),
        }

        # Open positions
        positions = client.get_all_positions()
        open_pos = []
        for pos in positions:
            entry = float(pos.avg_entry_price)
            current = float(pos.current_price)
            qty = float(pos.qty)
            market_val = float(pos.market_value)
            # unrealized_plpc from alpaca-py can be decimal (0.05) or pct (5.0) — normalise
            _raw_plpc = float(pos.unrealized_plpc)
            unrealized_plpc = _raw_plpc * 100 if abs(_raw_plpc) < 1 else _raw_plpc

            # Get sector from local trades log
            match = trades_df[trades_df["ticker"] == pos.symbol]
            sector = match.iloc[-1]["sector"] if not match.empty else "unknown"

            # Days held
            match_open = trades_df[
                (trades_df["ticker"] == pos.symbol) &
                (trades_df["status"] == "open")
            ]
            if not match_open.empty and pd.notna(match_open.iloc[-1]["open_date"]):
                open_date = pd.to_datetime(match_open.iloc[-1]["open_date"]).date()
                days_held = (date.today() - open_date).days
            else:
                days_held = 0

            open_pos.append({
                "ticker": pos.symbol,
                "sector": sector,
                "qty": round(qty, 4),
                "entry_price": round(entry, 2),
                "current_price": round(current, 2),
                "market_value": round(market_val, 2),
                "unrealized_pnl_pct": round(unrealized_plpc, 4),
                "unrealized_pnl_usd": round(float(pos.unrealized_pl), 2),
                "days_held": days_held,
                "days_remaining": max(0, HOLD_DAYS - days_held),
            })
        snapshot["open_positions"] = open_pos

        # ── Pending (unfilled) orders ──────────────────────────────────────────
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            open_orders = client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
            pending = []
            for o in open_orders:
                notional = None
                qty_val = None
                try:
                    notional = round(float(o.notional), 2) if o.notional else None
                except Exception:
                    pass
                try:
                    qty_val = round(float(o.qty), 4) if o.qty else None
                except Exception:
                    pass
                pending.append({
                    "order_id": str(o.id),
                    "ticker": str(o.symbol),
                    "side": str(o.side).replace("OrderSide.", ""),
                    "type": str(o.type).replace("OrderType.", ""),
                    "status": str(o.status).replace("OrderStatus.", ""),
                    "notional": notional,
                    "qty": qty_val,
                    "created_at": str(o.created_at)[:19].replace("T", " "),
                })
            snapshot["pending_orders"] = pending
        except Exception as pe:
            logger.warning("Could not fetch pending orders: %s", pe)
            snapshot["pending_orders"] = []

    except Exception as e:
        logger.error("Alpaca API error in portfolio snapshot: %s", e)
        snapshot["account"] = {"error": str(e)}

    # ── Summary stats ──────────────────────────────────────────────────────────
    closed_trades = snapshot["closed_trades"]
    if closed_trades:
        pnls = [t["pnl_pct"] for t in closed_trades if t["pnl_pct"] is not None]
        wins = [p for p in pnls if p > 0]
        snapshot["summary"] = {
            "total_trades": len(closed_trades),
            "win_rate": round(len(wins) / len(pnls) * 100, 1) if pnls else 0,
            "avg_pnl_pct": round(sum(pnls) / len(pnls), 4) if pnls else 0,
            "total_pnl_usd": round(sum(t["pnl_usd"] for t in closed_trades if t["pnl_usd"]), 2),
            "best_trade": max(closed_trades, key=lambda t: t["pnl_pct"] or -999),
            "worst_trade": min(closed_trades, key=lambda t: t["pnl_pct"] or 999),
        }

    _write_portfolio(snapshot)
    return snapshot


def _write_portfolio(snapshot: dict[str, Any]) -> None:
    with open(PORTFOLIO_JSON, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
    with open(PORTFOLIO_PUBLIC, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
    logger.info("✓ Portfolio snapshot written (%d open, %d closed)",
                len(snapshot.get("open_positions", [])),
                len(snapshot.get("closed_trades", [])))


# ─── Convenience: run full paper trading cycle ────────────────────────────────

def run_paper_trading_cycle(verbose: bool = True) -> dict[str, Any]:
    """
    Full cycle:
      1. Submit orders for today's top picks
      2. Sync fill prices for pending orders
      3. Close expired positions
      4. Build and export portfolio snapshot

    Returns portfolio snapshot dict.
    """
    import logging as _logging
    if verbose:
        _logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not ALPACA_KEY or not ALPACA_SECRET:
        logger.warning("⚠️  Alpaca keys missing — paper trading cycle skipped")
        return build_portfolio_snapshot()

    logger.info("━━━ Paper Trading Cycle ━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    # 1. Submit new orders
    submitted = submit_top_picks()
    if submitted:
        logger.info("  Submitted %d new order(s): %s",
                    len(submitted), [s["ticker"] for s in submitted])
    else:
        logger.info("  No new orders submitted")

    # 2. Sync fill prices
    sync_open_orders()

    # 3. Close expired positions
    closed = close_expired_positions()
    if closed:
        logger.info("  Auto-closed %d position(s): %s", len(closed), closed)

    # 4. Build snapshot
    snapshot = build_portfolio_snapshot()

    acct = snapshot.get("account") or {}
    if acct and "portfolio_value" in acct:
        logger.info("  Portfolio value: $%s | Unrealized P&L: %s%%",
                    acct.get("portfolio_value"),
                    acct.get("unrealized_plpc"))
    logger.info("  Open positions: %d | Closed trades: %d",
                len(snapshot.get("open_positions", [])),
                len(snapshot.get("closed_trades", [])))
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    return snapshot


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="GEOSTOCKS Paper Trader")
    parser.add_argument("--snapshot-only", action="store_true",
                        help="Only build portfolio snapshot, do not submit orders")
    args = parser.parse_args()

    if args.snapshot_only:
        snap = build_portfolio_snapshot()
    else:
        snap = run_paper_trading_cycle(verbose=True)

    print(json.dumps(snap, indent=2, default=str))
