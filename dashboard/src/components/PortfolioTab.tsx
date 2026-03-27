'use client';

import { useState, useEffect, useCallback } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, BarChart, Bar, Cell,
} from 'recharts';
import {
  PortfolioData, OpenPosition, ClosedTrade, DashboardData, BacktestRow, PendingOrder,
} from '@/lib/types';
import { AiExplainButton } from './AiExplainButton';

const c = {
  green:  'var(--green)',
  red:    'var(--red)',
  accent: 'var(--accent)',
  muted:  'var(--muted)',
  border: 'var(--border)',
  surface: 'var(--surface)',
  surface2: 'var(--surface-2)',
  fg:     'var(--foreground)',
};

function card(extra?: React.CSSProperties): React.CSSProperties {
  return {
    background: c.surface, border: `1px solid ${c.border}`,
    borderRadius: 12, padding: 20, ...extra,
  };
}

// ─── Sub-components ────────────────────────────────────────────────────────

function StatCard({ label, value, sub, color }: {
  label: string; value: string; sub?: string; color?: string;
}) {
  return (
    <div style={{ ...card(), flex: 1, minWidth: 130 }}>
      <div style={{ fontSize: 11, color: c.muted, marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 700, color: color ?? c.fg }}>{value}</div>
      {sub && <div style={{ fontSize: 11, color: c.muted, marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

function PnlBadge({ pct }: { pct: number | null }) {
  if (pct === null) return <span style={{ color: c.muted, fontSize: 12 }}>—</span>;
  const isPos = pct >= 0;
  return (
    <span style={{
      fontSize: 12, fontWeight: 600, padding: '2px 7px', borderRadius: 6,
      background: isPos ? 'rgba(35,134,54,0.15)' : 'rgba(218,54,51,0.15)',
      color: isPos ? c.green : c.red,
    }}>
      {isPos ? '+' : ''}{pct.toFixed(2)}%
    </span>
  );
}

function SectorTag({ sector }: { sector: string }) {
  const colors: Record<string, string> = {
    defense: '#1f6feb', energy: '#e8a84e', banking: '#3fb950',
    airlines: '#bc8cff', semiconductors: '#ff7b72',
  };
  return (
    <span style={{
      fontSize: 10, padding: '1px 6px', borderRadius: 6, fontWeight: 600,
      background: `${colors[sector] ?? '#888'}22`,
      color: colors[sector] ?? '#888',
      border: `1px solid ${colors[sector] ?? '#888'}44`,
    }}>
      {sector}
    </span>
  );
}

// ─── Empty state ──────────────────────────────────────────────────────────────

function EmptyState() {
  return (
    <div style={{
      display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
      gap: 16, padding: '60px 24px', textAlign: 'center',
    }}>
      <div style={{ fontSize: 48 }}>📂</div>
      <div style={{ fontSize: 18, fontWeight: 700 }}>No paper trades yet</div>
      <div style={{ fontSize: 13, color: c.muted, maxWidth: 420, lineHeight: 1.6 }}>
        The paper trader submits orders automatically on each live pipeline refresh.
        Click <strong style={{ color: c.fg }}>↻ Refresh</strong> in the header to
        run the live pipeline and queue orders for today&apos;s top picks.
      </div>
      <div style={{
        marginTop: 8, padding: '12px 20px', borderRadius: 10, fontSize: 12,
        background: 'rgba(31,111,235,0.08)', border: '1px solid rgba(31,111,235,0.2)',
        color: c.accent, lineHeight: 1.7, textAlign: 'left', maxWidth: 420,
      }}>
        <strong>How it works:</strong><br />
        1. Live pipeline runs &amp; scores today&apos;s picks<br />
        2. Top-3 picks are submitted as $500 paper orders<br />
        3. Positions auto-close after 7 calendar days<br />
        4. P&amp;L tracked here in real time
      </div>
    </div>
  );
}

// ─── Backtest Simulation Panel ────────────────────────────────────────────────

const SECTOR_COLORS: Record<string, string> = {
  defense: '#1f6feb', semiconductors: '#bc8cff',
  energy: '#d29922', banking: '#3fb950', airlines: '#f85149',
};

function BacktestSimulationPanel({ backtest }: { backtest: BacktestRow[] }) {
  // Simulate $500 per pick, top-3 picks per rebalance date
  // Group by date, take top 3 by composite_score
  const byDate: Record<string, BacktestRow[]> = {};
  for (const r of backtest) {
    if (!byDate[r.date]) byDate[r.date] = [];
    byDate[r.date].push(r);
  }

  const simTrades: Array<{
    date: string; ticker: string; sector: string; entry: number; pnl_pct: number; pnl_usd: number; won: boolean;
  }> = [];

  for (const [date, rows] of Object.entries(byDate)) {
    const top3 = [...rows].sort((a, b) => b.composite_score - a.composite_score).slice(0, 3);
    for (const r of top3) {
      if (r.forward_return == null) continue;
      const pnl_usd = 500 * r.forward_return;
      simTrades.push({
        date,
        ticker: r.ticker,
        sector: r.sector,
        entry: 500,
        pnl_pct: r.forward_return * 100,
        pnl_usd,
        won: r.forward_return > 0,
      });
    }
  }

  simTrades.sort((a, b) => (a.date < b.date ? -1 : 1));

  if (simTrades.length === 0) return null;

  const wins    = simTrades.filter(t => t.won).length;
  const winRate = (wins / simTrades.length) * 100;
  const totalPnl = simTrades.reduce((s, t) => s + t.pnl_usd, 0);
  const avgPnl   = simTrades.reduce((s, t) => s + t.pnl_pct, 0) / simTrades.length;

  // Cumulative P&L curve
  let cum = 0;
  const curveData = simTrades.map(t => {
    cum += t.pnl_usd;
    return { date: t.date.slice(5), cum: +cum.toFixed(2) };
  });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div style={{
        padding: '10px 16px', borderRadius: 10, fontSize: 12,
        background: 'rgba(210,153,34,0.08)', border: '1px solid rgba(210,153,34,0.2)',
        color: '#d29922', lineHeight: 1.6,
      }}>
        📜 <strong>Historical Simulation</strong> — Simulated $500 per top-3 pick across 10 backtest rebalance dates (Dec 2025 – Mar 2026). No real money. Paper portfolio orders will appear above once the market opens and the pipeline runs.
      </div>

      {/* Stats row */}
      <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
        {[
          { label: 'Simulated Trades',  value: String(simTrades.length),                         sub: 'Top-3 picks × 10 dates',  color: undefined },
          { label: 'Win Rate',          value: `${winRate.toFixed(1)}%`,                           sub: `${wins}W / ${simTrades.length - wins}L`, color: winRate >= 50 ? c.green : c.red },
          { label: 'Total Sim P&L',     value: `${totalPnl >= 0 ? '+' : ''}$${totalPnl.toFixed(0)}`, sub: 'On $500-per-trade sizing', color: totalPnl >= 0 ? c.green : c.red },
          { label: 'Avg P&L / Trade',   value: `${avgPnl >= 0 ? '+' : ''}${avgPnl.toFixed(2)}%`, sub: 'Per position',             color: avgPnl >= 0 ? c.green : c.red },
        ].map(s => (
          <div key={s.label} style={{ ...card(), flex: 1, minWidth: 130 }}>
            <div style={{ fontSize: 11, color: c.muted, marginBottom: 4 }}>{s.label}</div>
            <div style={{ fontSize: 20, fontWeight: 700, color: s.color ?? c.fg }}>{s.value}</div>
            {s.sub && <div style={{ fontSize: 11, color: c.muted, marginTop: 2 }}>{s.sub}</div>}
          </div>
        ))}
      </div>

      {/* Cumulative P&L curve */}
      <div style={card()}>
        <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 4 }}>📈 Cumulative Simulated P&L</div>
        <div style={{ fontSize: 11, color: c.muted, marginBottom: 12 }}>$500 × top-3 picks per rebalance date · Dec 2025 – Mar 2026</div>
        <ResponsiveContainer width="100%" height={180}>
          <LineChart data={curveData} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
            <XAxis dataKey="date" tick={{ fontSize: 10, fill: c.muted }} />
            <YAxis tick={{ fontSize: 10, fill: c.muted }} tickFormatter={v => `$${v}`} />
            <Tooltip contentStyle={{ background: '#1c2128', border: '1px solid #30363d', borderRadius: 8 }} formatter={(v) => { const n = Number(v); return [`${n >= 0 ? '+' : ''}$${n.toFixed(2)}`, 'Cumulative P&L']; }} />
            <ReferenceLine y={0} stroke={c.muted} strokeDasharray="4 4" />
            <Line type="monotone" dataKey="cum" stroke={totalPnl >= 0 ? c.green : c.red} strokeWidth={2} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Trades table */}
      <div style={card()}>
        <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 14 }}>📋 Simulated Trades ({simTrades.length})</div>
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
            <thead>
              <tr style={{ borderBottom: `1px solid ${c.border}` }}>
                {['Date','Ticker','Sector','P&L %','P&L $','Result'].map(h => (
                  <th key={h} style={{ padding: '6px 10px', textAlign: 'left', fontSize: 10, color: c.muted, textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {simTrades.map((t, i) => (
                <tr key={i} style={{ borderBottom: `1px solid ${c.border}` }}
                  onMouseEnter={e => (e.currentTarget.style.background = c.surface2)}
                  onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}>
                  <td style={{ padding: '7px 10px', color: c.muted, fontSize: 11 }}>{t.date.slice(5)}</td>
                  <td style={{ padding: '7px 10px', fontWeight: 700 }}>{t.ticker}</td>
                  <td style={{ padding: '7px 10px' }}>
                    <span style={{ fontSize: 10, padding: '1px 6px', borderRadius: 6, fontWeight: 600, background: `${SECTOR_COLORS[t.sector] ?? '#888'}22`, color: SECTOR_COLORS[t.sector] ?? '#888', border: `1px solid ${SECTOR_COLORS[t.sector] ?? '#888'}44` }}>{t.sector}</span>
                  </td>
                  <td style={{ padding: '7px 10px', color: t.pnl_pct >= 0 ? c.green : c.red, fontWeight: 600 }}>{t.pnl_pct >= 0 ? '+' : ''}{t.pnl_pct.toFixed(2)}%</td>
                  <td style={{ padding: '7px 10px', color: t.pnl_usd >= 0 ? c.green : c.red }}>{t.pnl_usd >= 0 ? '+' : ''}${t.pnl_usd.toFixed(2)}</td>
                  <td style={{ padding: '7px 10px' }}>{t.won ? '✅' : '❌'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function PnlCurve({ closed }: { closed: ClosedTrade[] }) {
  const sorted = [...closed]
    .filter(t => t.pnl_pct !== null && t.close_date)
    .sort((a, b) => (a.close_date! > b.close_date! ? 1 : -1));

  if (sorted.length < 2) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center',
        height: 160, color: c.muted, fontSize: 12 }}>
        Need at least 2 closed trades for P&L curve
      </div>
    );
  }

  let cumulative = 0;
  const data = sorted.map(t => {
    cumulative += t.pnl_pct!;
    return { date: t.close_date!.slice(5), cum_pnl: +cumulative.toFixed(2) };
  });

  const maxVal = Math.max(...data.map(d => d.cum_pnl));
  const minVal = Math.min(...data.map(d => d.cum_pnl));
  const isPositive = (data[data.length - 1]?.cum_pnl ?? 0) >= 0;

  return (
    <ResponsiveContainer width="100%" height={180}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
        <XAxis dataKey="date" tick={{ fontSize: 10, fill: c.muted }} />
        <YAxis
          domain={[Math.min(minVal - 2, -5), Math.max(maxVal + 2, 5)]}
          tick={{ fontSize: 10, fill: c.muted }}
          tickFormatter={v => `${v > 0 ? '+' : ''}${v.toFixed(0)}%`}
        />
        <Tooltip
          contentStyle={{ background: '#1c2128', border: '1px solid #30363d', borderRadius: 8 }}
          formatter={(v) => { const n = Number(v); return [`${n >= 0 ? '+' : ''}${n.toFixed(2)}%`, 'Cumulative P&L']; }}
        />
        <ReferenceLine y={0} stroke={c.muted} strokeDasharray="4 4" />
        <Line
          type="monotone" dataKey="cum_pnl"
          stroke={isPositive ? c.green : c.red}
          strokeWidth={2} dot={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

// ─── Per-trade P&L bar chart ──────────────────────────────────────────────────

function TradeBarChart({ closed }: { closed: ClosedTrade[] }) {
  const valid = closed.filter(t => t.pnl_pct !== null);
  if (valid.length === 0) return null;

  const data = valid.map(t => ({
    name: t.ticker,
    pnl: t.pnl_pct!,
  }));

  return (
    <ResponsiveContainer width="100%" height={140}>
      <BarChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" vertical={false} />
        <XAxis dataKey="name" tick={{ fontSize: 10, fill: c.muted }} />
        <YAxis tick={{ fontSize: 10, fill: c.muted }} tickFormatter={v => `${v}%`} />
        <Tooltip
          contentStyle={{ background: '#1c2128', border: '1px solid #30363d', borderRadius: 8 }}
          formatter={(v) => { const n = Number(v); return [`${n >= 0 ? '+' : ''}${n.toFixed(2)}%`, 'P&L']; }}
        />
        <ReferenceLine y={0} stroke={c.muted} />
        <Bar dataKey="pnl" radius={[4, 4, 0, 0]}>
          {data.map((d, i) => (
            <Cell key={i} fill={d.pnl >= 0 ? c.green : c.red} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// ─── Open positions table ─────────────────────────────────────────────────────

function OpenPositionsTable({ positions }: { positions: OpenPosition[] }) {
  if (positions.length === 0) {
    return (
      <div style={{ color: c.muted, fontSize: 12, padding: '12px 0', textAlign: 'center' }}>
        No open positions
      </div>
    );
  }

  const th: React.CSSProperties = {
    padding: '8px 10px', fontSize: 11, color: c.muted, fontWeight: 500,
    borderBottom: `1px solid ${c.border}`, textAlign: 'left',
  };
  const td: React.CSSProperties = {
    padding: '10px 10px', fontSize: 13, borderBottom: `1px solid ${c.border}`,
  };

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr>
            <th style={th}>Ticker</th>
            <th style={th}>Sector</th>
            <th style={th}>Qty</th>
            <th style={th}>Entry</th>
            <th style={th}>Current</th>
            <th style={th}>Value</th>
            <th style={th}>Unrealized P&L</th>
            <th style={th}>Days Held</th>
            <th style={th}>Close In</th>
          </tr>
        </thead>
        <tbody>
          {positions.map((pos, i) => {
            const isPos = pos.unrealized_pnl_pct >= 0;
            return (
              <tr key={i} style={{ transition: 'background 0.1s' }}
                onMouseEnter={e => (e.currentTarget.style.background = c.surface2)}
                onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}>
                <td style={{ ...td, fontWeight: 700 }}>{pos.ticker}</td>
                <td style={td}><SectorTag sector={pos.sector} /></td>
                <td style={{ ...td, color: c.muted }}>{pos.qty.toFixed(4)}</td>
                <td style={td}>${pos.entry_price.toFixed(2)}</td>
                <td style={{ ...td, fontWeight: 600 }}>${pos.current_price.toFixed(2)}</td>
                <td style={td}>${pos.market_value.toFixed(2)}</td>
                <td style={td}>
                  <span style={{ color: isPos ? c.green : c.red, fontWeight: 600, fontSize: 12 }}>
                    {isPos ? '+' : ''}{pos.unrealized_pnl_pct.toFixed(2)}%
                  </span>
                  <span style={{ fontSize: 11, color: c.muted, marginLeft: 5 }}>
                    ({isPos ? '+' : ''}${pos.unrealized_pnl_usd.toFixed(2)})
                  </span>
                </td>
                <td style={{ ...td, color: c.muted }}>{pos.days_held}d</td>
                <td style={td}>
                  <span style={{
                    fontSize: 11, padding: '2px 7px', borderRadius: 6,
                    background: pos.days_remaining <= 1 ? 'rgba(218,54,51,0.12)' : 'rgba(255,255,255,0.05)',
                    color: pos.days_remaining <= 1 ? c.red : c.muted,
                  }}>
                    {pos.days_remaining}d
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ─── Closed trades table ──────────────────────────────────────────────────────

function ClosedTradesTable({ trades }: { trades: ClosedTrade[] }) {
  if (trades.length === 0) {
    return (
      <div style={{ color: c.muted, fontSize: 12, padding: '12px 0', textAlign: 'center' }}>
        No closed trades yet
      </div>
    );
  }

  const th: React.CSSProperties = {
    padding: '8px 10px', fontSize: 11, color: c.muted, fontWeight: 500,
    borderBottom: `1px solid ${c.border}`, textAlign: 'left',
  };
  const td: React.CSSProperties = {
    padding: '10px 10px', fontSize: 13, borderBottom: `1px solid ${c.border}`,
  };

  const sorted = [...trades].sort((a, b) =>
    (b.close_date ?? '') > (a.close_date ?? '') ? 1 : -1,
  );

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr>
            <th style={th}>Ticker</th>
            <th style={th}>Sector</th>
            <th style={th}>Opened</th>
            <th style={th}>Closed</th>
            <th style={th}>Entry</th>
            <th style={th}>Exit</th>
            <th style={th}>P&L %</th>
            <th style={th}>P&L $</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((t, i) => (
            <tr key={i}
              onMouseEnter={e => (e.currentTarget.style.background = c.surface2)}
              onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}>
              <td style={{ ...td, fontWeight: 700 }}>
                {t.ticker}
                {t.won === true  && <span style={{ marginLeft: 6, fontSize: 10 }}>✅</span>}
                {t.won === false && <span style={{ marginLeft: 6, fontSize: 10 }}>❌</span>}
              </td>
              <td style={td}><SectorTag sector={t.sector} /></td>
              <td style={{ ...td, color: c.muted, fontSize: 11 }}>{t.open_date?.slice(5)}</td>
              <td style={{ ...td, color: c.muted, fontSize: 11 }}>{t.close_date?.slice(5) ?? '—'}</td>
              <td style={td}>{t.entry_price != null ? `$${t.entry_price.toFixed(2)}` : '—'}</td>
              <td style={td}>{t.close_price != null ? `$${t.close_price.toFixed(2)}` : '—'}</td>
              <td style={td}><PnlBadge pct={t.pnl_pct} /></td>
              <td style={{ ...td, color: t.pnl_usd != null ? (t.pnl_usd >= 0 ? c.green : c.red) : c.muted }}>
                {t.pnl_usd != null ? `${t.pnl_usd >= 0 ? '+' : ''}$${t.pnl_usd.toFixed(2)}` : '—'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ─── Pending orders panel ─────────────────────────────────────────────────────

function PendingOrdersPanel({ orders }: { orders: PendingOrder[] }) {
  if (orders.length === 0) return null;

  const statusColor = (s: string) => {
    if (s.toLowerCase() === 'accepted' || s.toLowerCase() === 'pending_new') return '#3fb950';
    if (s.toLowerCase() === 'new') return '#d29922';
    return '#888';
  };

  return (
    <div style={{
      ...card(),
      border: '1px solid rgba(210,153,34,0.35)',
      background: 'rgba(210,153,34,0.04)',
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
        <span style={{ fontSize: 20 }}>🕐</span>
        <div>
          <div style={{ fontWeight: 700, fontSize: 14 }}>
            Pending Orders ({orders.length}) — Awaiting Market Open
          </div>
          <div style={{ fontSize: 12, color: c.muted, marginTop: 2, lineHeight: 1.5 }}>
            These orders were submitted and accepted by Alpaca. They will fill automatically
            when the US market opens (Mon–Fri 9:30am–4pm ET). Check back then!
          </div>
        </div>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
          <thead>
            <tr style={{ borderBottom: `1px solid ${c.border}` }}>
              {['Ticker', 'Side', 'Order Type', 'Amount', 'Status', 'Submitted'].map(h => (
                <th key={h} style={{
                  padding: '6px 10px', textAlign: 'left', fontSize: 10, color: c.muted,
                  textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 600,
                }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {orders.map((o, i) => (
              <tr key={i}
                onMouseEnter={e => (e.currentTarget.style.background = c.surface2)}
                onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                style={{ borderBottom: `1px solid ${c.border}` }}>
                <td style={{ padding: '8px 10px', fontWeight: 700, fontSize: 13 }}>{o.ticker}</td>
                <td style={{ padding: '8px 10px' }}>
                  <span style={{
                    fontSize: 10, padding: '2px 7px', borderRadius: 6, fontWeight: 700,
                    background: 'rgba(35,134,54,0.15)', color: '#3fb950',
                    border: '1px solid rgba(35,134,54,0.3)',
                  }}>
                    {o.side.toUpperCase()}
                  </span>
                </td>
                <td style={{ padding: '8px 10px', color: c.muted, textTransform: 'capitalize' }}>
                  {o.type.toLowerCase()}
                </td>
                <td style={{ padding: '8px 10px', fontWeight: 600 }}>
                  {o.notional != null ? `$${o.notional.toFixed(2)}` : o.qty != null ? `${o.qty} shares` : '—'}
                </td>
                <td style={{ padding: '8px 10px' }}>
                  <span style={{
                    fontSize: 10, padding: '2px 7px', borderRadius: 6, fontWeight: 600,
                    background: `${statusColor(o.status)}22`,
                    color: statusColor(o.status),
                    border: `1px solid ${statusColor(o.status)}44`,
                    textTransform: 'capitalize',
                  }}>
                    {o.status}
                  </span>
                </td>
                <td style={{ padding: '8px 10px', color: c.muted, fontSize: 11 }}>{o.created_at}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div style={{
        marginTop: 12, padding: '10px 14px', borderRadius: 8, fontSize: 11,
        background: 'rgba(31,111,235,0.07)', border: '1px solid rgba(31,111,235,0.15)',
        color: c.muted, lineHeight: 1.6,
      }}>
        💡 <strong style={{ color: c.fg }}>What happens next:</strong> When the US market opens,
        Alpaca executes these at the best available price. They then appear in{' '}
        <strong style={{ color: c.fg }}>Open Positions</strong> above with live P&L.
        After 7 days, the system auto-closes them and records the final P&L in{' '}
        <strong style={{ color: c.fg }}>Closed Trades</strong>.
      </div>
    </div>
  );
}

// ─── Main component ───────────────────────────────────────────────────────────

export function PortfolioTab({ data: dashData }: { data: DashboardData }) {
  const [data, setData] = useState<PortfolioData | null>(null);
  const [loading, setLoading] = useState(true);
  const [lastFetch, setLastFetch] = useState<string>('');
  const [showSim, setShowSim] = useState(true);

  const load = useCallback(() => {
    fetch('/api/portfolio?t=' + Date.now())
      .then(r => r.json())
      .then((d: PortfolioData) => {
        setData(d);
        setLoading(false);
        setLastFetch(new Date().toLocaleTimeString());
      })
      .catch(() => setLoading(false));
  }, []);

  useEffect(() => {
    load();
    const interval = setInterval(load, 60_000); // refresh every 60s
    return () => clearInterval(interval);
  }, [load]);

  if (loading) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: 300, color: c.muted }}>
        Loading portfolio…
      </div>
    );
  }

  if (!data) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: 300, color: 'var(--red)' }}>
        Failed to load portfolio data
      </div>
    );
  }

  const { account, open_positions, pending_orders, closed_trades, summary } = data;
  const hasPending = (pending_orders ?? []).length > 0;
  const hasActivity = open_positions.length > 0 || closed_trades.length > 0;
  const hasAccount = account && !account.error && account.portfolio_value > 0;
  const hasClosed = closed_trades.filter(t => t.pnl_pct !== null).length > 0;

  // AI context for explain button
  const portfolioContext = [
    hasAccount ? `Portfolio value: $${account!.portfolio_value.toLocaleString()}, cash: $${account!.cash.toLocaleString()}, unrealized P&L: ${account!.unrealized_plpc.toFixed(2)}%` : 'No account data',
    `Open positions: ${open_positions.length}`,
    `Closed trades: ${closed_trades.length}`,
    summary.total_trades ? `Win rate: ${summary.win_rate}%, avg P&L: ${summary.avg_pnl_pct?.toFixed(2)}%, total P&L $: $${summary.total_pnl_usd}` : '',
  ].filter(Boolean).join('. ');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>

      {/* Header row */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <h2 style={{ margin: 0, fontSize: 18, fontWeight: 700 }}>📂 Paper Portfolio</h2>
          <p style={{ margin: '4px 0 0', fontSize: 12, color: c.muted }}>
            Alpaca Paper Trading · $500 per pick · 7-day hold · Auto-close
            {lastFetch && <span> · Updated {lastFetch}</span>}
          </p>
        </div>
        <button onClick={load} style={{
          padding: '5px 12px', borderRadius: 8, border: `1px solid ${c.border}`,
          background: c.surface, color: c.fg, fontSize: 12, cursor: 'pointer',
        }}>↻ Refresh</button>
      </div>

      {/* Note if no Alpaca data */}
      {account?.error && (
        <div style={{
          padding: '10px 16px', borderRadius: 10, fontSize: 12,
          background: 'rgba(218,54,51,0.08)', border: '1px solid rgba(218,54,51,0.2)',
          color: 'var(--red)',
        }}>
          ⚠️ Alpaca API error: {account.error}
        </div>
      )}

      {!hasActivity ? (
        <>
          {/* Pending orders — show prominently if orders are submitted */}
          {hasPending && <PendingOrdersPanel orders={pending_orders ?? []} />}

          {/* Waiting-for-orders notice — only show if no pending orders either */}
          {!hasPending && (
          <div style={{
            padding: '14px 20px', borderRadius: 12,
            background: 'rgba(31,111,235,0.07)', border: '1px solid rgba(31,111,235,0.2)',
            display: 'flex', alignItems: 'flex-start', gap: 14,
          }}>
            <span style={{ fontSize: 24, flexShrink: 0 }}>⏳</span>
            <div>
              <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 4 }}>Waiting for first paper trade</div>
              <div style={{ fontSize: 12, color: c.muted, lineHeight: 1.6 }}>
                The paper trader submits $500 orders for the top-3 model picks on each live pipeline run. Hit <strong style={{ color: c.fg }}>↻ Refresh</strong> in the header to trigger it. Orders submit during US market hours (Mon–Fri 9:30am–4pm ET).
              </div>
              <div style={{ display: 'flex', gap: 20, marginTop: 10, fontSize: 11, color: c.muted }}>
                <span>1. Refresh → pipeline runs</span>
                <span>2. Top-3 picks → $500 orders submitted</span>
                <span>3. Auto-closes after 7 days</span>
                <span>4. P&L tracked here</span>
              </div>
            </div>
          </div>
          )}

          {/* Alpaca account balance — always show even if no positions */}
          {hasAccount && (
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <StatCard label="Paper Account Value" value={`$${account!.portfolio_value.toLocaleString(undefined, { minimumFractionDigits: 2 })}`} sub="Alpaca paper account — no real money" />
              <StatCard label="Available Cash" value={`$${account!.cash.toLocaleString(undefined, { minimumFractionDigits: 2 })}`} sub="Ready to deploy on next refresh" />
              <StatCard label="Open Positions" value="0" sub="Waiting for first trade" />
              <StatCard label="Buying Power" value={`$${account!.buying_power.toLocaleString(undefined, { minimumFractionDigits: 2 })}`} sub="2× margin available" />
            </div>
          )}

          {/* Historical Backtest Performance — primary content while portfolio is empty */}
          <div style={card()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>📜 Historical Backtest Performance</div>
                <div style={{ fontSize: 12, color: c.muted, marginTop: 2 }}>
                  Simulated $500 × top-3 picks across 10 rebalance dates · Dec 2025 – Mar 2026 · Shows what live trading would have looked like
                </div>
              </div>
              <button onClick={() => setShowSim(s => !s)} style={{
                padding: '4px 12px', borderRadius: 8, border: `1px solid ${c.border}`,
                background: c.surface, color: c.muted, fontSize: 11, cursor: 'pointer',
              }}>{showSim ? '▲ Collapse' : '▼ Expand'}</button>
            </div>
            {showSim && <BacktestSimulationPanel backtest={dashData.backtest} />}
            {!showSim && (
              <div style={{ fontSize: 12, color: c.muted, padding: '4px 0' }}>
                Click Expand to see simulated trades, win rate, cumulative P&L curve, and per-trade breakdown.
              </div>
            )}
          </div>
        </>
      ) : (
        <>
          {/* Pending orders — show at top if any are still awaiting fill */}
          {hasPending && <PendingOrdersPanel orders={pending_orders ?? []} />}

          {/* Account stats row */}
          {hasAccount && (
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <StatCard
                label="Portfolio Value"
                value={`$${account!.portfolio_value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`}
                sub="Alpaca paper account"
              />
              <StatCard
                label="Unrealized P&L"
                value={`${account!.unrealized_plpc >= 0 ? '+' : ''}${account!.unrealized_plpc.toFixed(2)}%`}
                sub={`$${account!.unrealized_pl >= 0 ? '+' : ''}${account!.unrealized_pl.toFixed(2)}`}
                color={account!.unrealized_plpc >= 0 ? c.green : c.red}
              />
              <StatCard label="Cash" value={`$${account!.cash.toLocaleString(undefined, { minimumFractionDigits: 2 })}`} sub="Available" />
              <StatCard label="Open Positions" value={String(open_positions.length)} sub={`of ${TOP_N} max`} />
              {summary.total_trades != null && (
                <StatCard
                  label="Win Rate"
                  value={`${summary.win_rate?.toFixed(1)}%`}
                  sub={`${summary.total_trades} closed trades`}
                  color={summary.win_rate! >= 50 ? c.green : c.red}
                />
              )}
            </div>
          )}

          {/* Charts row */}
          {hasClosed && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
              {/* Cumulative P&L curve */}
              <div style={card()}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 14 }}>Cumulative P&L</div>
                    <div style={{ fontSize: 11, color: c.muted }}>Closed trades, stacked</div>
                  </div>
                  <AiExplainButton
                    chartId="portfolio-pnl-curve"
                    chartContext={`Paper trading cumulative P&L curve. ${portfolioContext}`}
                  />
                </div>
                <PnlCurve closed={closed_trades} />
              </div>

              {/* Per-trade bar chart */}
              <div style={card()}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 14 }}>Per-Trade P&L</div>
                    <div style={{ fontSize: 11, color: c.muted }}>Each closed position</div>
                  </div>
                  <AiExplainButton
                    chartId="portfolio-trade-bars"
                    chartContext={`Paper trading per-trade P&L bar chart. ${portfolioContext}`}
                  />
                </div>
                <TradeBarChart closed={closed_trades} />
              </div>
            </div>
          )}

          {/* Open positions */}
          <div style={card()}>
            <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 14 }}>
              🟢 Open Positions ({open_positions.length})
            </div>
            <OpenPositionsTable positions={open_positions} />
          </div>

          {/* Closed trades */}
          {closed_trades.length > 0 && (
            <div style={card()}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
                <div style={{ fontWeight: 600, fontSize: 14 }}>
                  📋 Closed Trades ({closed_trades.length})
                </div>
                {summary.total_trades != null && (
                  <div style={{ display: 'flex', gap: 16, fontSize: 12 }}>
                    <span style={{ color: c.green }}>
                      ✅ {closed_trades.filter(t => t.won).length} wins
                    </span>
                    <span style={{ color: c.red }}>
                      ❌ {closed_trades.filter(t => t.won === false).length} losses
                    </span>
                    <span style={{ color: c.fg }}>
                      Total: {summary.total_pnl_usd != null
                        ? `${summary.total_pnl_usd >= 0 ? '+' : ''}$${summary.total_pnl_usd.toFixed(2)}`
                        : '—'}
                    </span>
                  </div>
                )}
              </div>
              <ClosedTradesTable trades={closed_trades} />
            </div>
          )}

          {/* How it works footer */}
          <div style={{
            padding: '12px 16px', borderRadius: 10, fontSize: 12,
            background: 'rgba(31,111,235,0.06)', border: '1px solid rgba(31,111,235,0.15)',
            color: c.muted, lineHeight: 1.7,
          }}>
            💡 <strong style={{ color: c.fg }}>Paper Trading</strong> — no real money.
            Each ↻ Refresh auto-submits $500 market orders for today&apos;s top-3 model picks.
            Positions close automatically after 7 days to match the 7-day prediction horizon.
          </div>

          {/* Historical Simulation — always show below live trades */}
          <div style={card()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>📜 Historical Backtest Performance</div>
                <div style={{ fontSize: 12, color: c.muted, marginTop: 2 }}>Simulated strategy across 10 rebalance dates · Dec 2025 – Mar 2026</div>
              </div>
              <button onClick={() => setShowSim(s => !s)} style={{ padding: '4px 12px', borderRadius: 8, border: `1px solid ${c.border}`, background: c.surface, color: c.muted, fontSize: 11, cursor: 'pointer' }}>
                {showSim ? 'Hide' : 'Show'}
              </button>
            </div>
            {showSim && <BacktestSimulationPanel backtest={dashData.backtest} />}
            {!showSim && <div style={{ fontSize: 12, color: c.muted }}>Click Show to see simulated trades, win rate, and P&L curve.</div>}
          </div>
        </>
      )}
    </div>
  );
}

const TOP_N = 3;
