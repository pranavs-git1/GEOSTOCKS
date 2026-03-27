'use client';

import { useState, useEffect, useCallback } from 'react';
import { DashboardData } from '@/lib/types';
import { PredictionsTab } from './PredictionsTab';
import { BriefingTab } from './BriefingTab';
import { BacktestTab } from './BacktestTab';
import { ModelsTab } from './ModelsTab';
import { ChatSidebar } from './ChatSidebar';
import { AlertBanner } from './AlertBanner';
import { PortfolioTab } from './PortfolioTab';

const NAV = [
  { id: 'predictions', label: 'Predictions', icon: '📊' },
  { id: 'briefing',    label: 'Briefing',    icon: '🌍' },
  { id: 'backtest',    label: 'Backtest',    icon: '📈' },
  { id: 'models',      label: 'Models',      icon: '🤖' },
  { id: 'portfolio',   label: 'Portfolio',   icon: '📂' },
];

const TAB_CONTEXT: Record<string, string> = {
  predictions: 'Sector predictions page — shows top stock picks per predicted-UP sector, composite scores, confidence, and forward returns.',
  briefing: 'Daily geopolitical briefing page — shows LLM-generated briefings with risk level and sector impact analysis.',
  backtest: 'Backtest results page — shows cumulative P&L vs S&P 500, sector excess returns, and model CV accuracy / AUC.',
  models: 'Models page — shows ensemble architecture (XGBoost 40% + LightGBM 40% + Logistic 20%), data sources, and per-sector model metrics.',
  portfolio: 'Portfolio page — Alpaca paper trading, live open positions, P&L curve for closed trades, win rate, and Sharpe vs benchmark.',
};

export function Dashboard() {
  const [tab, setTab] = useState('predictions');
  const [data, setData] = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshStatus, setRefreshStatus] = useState<{ msg: string; ok: boolean } | null>(null);

  const loadData = useCallback(() => {
    fetch('/dashboard_data.json?t=' + Date.now())
      .then(r => r.json())
      .then(d => { setData(d); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  useEffect(() => { loadData(); }, [loadData]);

  const handleRefresh = async () => {
    setRefreshing(true);
    setRefreshStatus(null);

    try {
      // 1. Fire the pipeline (returns immediately)
      const startRes = await fetch('/api/refresh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ skipGdelt: true }),
      });
      const startJson = await startRes.json();
      if (startJson.error) {
        setRefreshStatus({ msg: `✗ Failed to start: ${startJson.error}`, ok: false });
        setRefreshing(false);
        return;
      }

      setRefreshStatus({ msg: '⏳ Pipeline running…', ok: true });

      // 2. Poll GET /api/refresh every 5s until done or error
      const poll = async (): Promise<void> => {
        try {
          const res  = await fetch('/api/refresh?t=' + Date.now());
          const json = await res.json();

          if (json.state === 'done') {
            setRefreshStatus({
              msg: `✓ Refreshed — ${json.picks_count} picks (${json.duration_s}s)`,
              ok: true,
            });
            loadData(); // reload dashboard_data.json
            setRefreshing(false);
            setTimeout(() => setRefreshStatus(null), 8000);
          } else if (json.state === 'error') {
            setRefreshStatus({ msg: `✗ Pipeline error: ${json.error ?? 'unknown'}`, ok: false });
            setRefreshing(false);
            setTimeout(() => setRefreshStatus(null), 10000);
          } else {
            // still running — poll again in 5s
            setTimeout(poll, 5000);
          }
        } catch {
          setTimeout(poll, 5000); // network blip — retry
        }
      };

      // Start polling after 8s (give pipeline time to start)
      setTimeout(poll, 8000);

    } catch (e: unknown) {
      setRefreshStatus({ msg: `✗ Network error: ${e instanceof Error ? e.message : String(e)}`, ok: false });
      setRefreshing(false);
      setTimeout(() => setRefreshStatus(null), 8000);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', background: 'var(--background)' }}>
      {/* Top Nav */}
      <header style={{
        height: 52, display: 'flex', alignItems: 'center', padding: '0 20px',
        borderBottom: '1px solid var(--border)', background: 'var(--surface)',
        gap: 8, flexShrink: 0, zIndex: 10,
      }}>
        {/* Logo */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginRight: 24 }}>
          <div style={{
            width: 28, height: 28, borderRadius: 7,
            background: 'linear-gradient(135deg, #1f6feb, #bc8cff)',
            display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 14,
          }}>🌐</div>
          <span style={{ fontWeight: 700, fontSize: 15, letterSpacing: '-0.02em' }}>GEOSTOCKS</span>
          <span style={{
            fontSize: 10, padding: '1px 6px', borderRadius: 10,
            background: 'rgba(31,111,235,0.15)', color: 'var(--accent)',
            border: '1px solid rgba(31,111,235,0.3)', fontWeight: 600,
          }}>ALPHA</span>
        </div>

        {/* Nav tabs */}
        <nav style={{ display: 'flex', gap: 2 }}>
          {NAV.map(n => (
            <button key={n.id} onClick={() => setTab(n.id)} style={{
              padding: '6px 14px', borderRadius: 8, border: 'none', cursor: 'pointer',
              background: tab === n.id ? 'var(--surface-2)' : 'transparent',
              color: tab === n.id ? 'var(--foreground)' : 'var(--muted)',
              fontWeight: tab === n.id ? 600 : 400, fontSize: 13, transition: 'all 0.15s',
              display: 'flex', alignItems: 'center', gap: 6,
            }}>
              <span>{n.icon}</span>{n.label}
            </button>
          ))}
        </nav>

        {/* Right status */}
        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 12 }}>
          {/* Refresh status toast */}
          {refreshStatus && (
            <span style={{
              fontSize: 11, padding: '3px 10px', borderRadius: 8,
              background: refreshStatus.ok ? 'rgba(35,134,54,0.15)' : 'rgba(218,54,51,0.15)',
              color: refreshStatus.ok ? 'var(--green)' : 'var(--red)',
              border: `1px solid ${refreshStatus.ok ? 'rgba(35,134,54,0.3)' : 'rgba(218,54,51,0.3)'}`,
              maxWidth: 300, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
            }}>
              {refreshStatus.msg}
            </span>
          )}

          {/* Data date */}
          {data && (
            <span style={{ fontSize: 11, color: 'var(--muted)' }}>
              Data: {data.latest_ranking_date}
            </span>
          )}

          {/* Refresh button */}
          <button
            onClick={handleRefresh}
            disabled={refreshing}
            title="Re-run live pipeline (fetches latest market, news, macro, and generates new picks)"
            style={{
              display: 'flex', alignItems: 'center', gap: 5,
              padding: '5px 12px', borderRadius: 8, border: '1px solid var(--border)',
              background: refreshing ? 'var(--surface-2)' : 'var(--surface)',
              color: refreshing ? 'var(--muted)' : 'var(--foreground)',
              fontSize: 12, fontWeight: 500, cursor: refreshing ? 'not-allowed' : 'pointer',
              transition: 'all 0.15s',
            }}
          >
            <span style={{
              display: 'inline-block',
              animation: refreshing ? 'spin 1s linear infinite' : 'none',
            }}>↻</span>
            {refreshing ? 'Refreshing…' : 'Refresh'}
          </button>

          <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, color: 'var(--green)' }}>
            <span style={{ width: 7, height: 7, borderRadius: '50%', background: 'var(--green)', display: 'inline-block' }} />
            Live
          </div>
        </div>
      </header>

      {/* Alert Banner — mounts below header, above body */}
      <AlertBanner />

      {/* Body: main content + chat sidebar */}
      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        {/* Main content */}
        <main style={{ flex: 1, overflowY: 'auto', padding: '20px 24px' }}>
          {loading && (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: 200, color: 'var(--muted)', fontSize: 14 }}>
              Loading dashboard data...
            </div>
          )}

          {!loading && !data && (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: 200, color: 'var(--red)', fontSize: 14 }}>
              Failed to load dashboard_data.json
            </div>
          )}

          {!loading && data && (
            <>
              {tab === 'predictions' && <PredictionsTab data={data} />}
              {tab === 'briefing'    && <BriefingTab data={data} />}
              {tab === 'backtest'    && <BacktestTab data={data} />}
              {tab === 'models'      && <ModelsTab data={data} />}
              {tab === 'portfolio'   && <PortfolioTab data={data} />}
            </>
          )}
        </main>

        {/* Persistent Chat Sidebar */}
        <aside style={{ width: 300, flexShrink: 0 }}>
          <ChatSidebar pageContext={TAB_CONTEXT[tab]} />
        </aside>
      </div>
    </div>
  );
}
