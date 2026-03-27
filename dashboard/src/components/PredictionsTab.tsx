'use client';

import { useState, useMemo } from 'react';
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, Tooltip, Cell, CartesianGrid,
} from 'recharts';
import { DashboardData, Pick, SectorScore } from '@/lib/types';
import { AiExplainButton } from './AiExplainButton';

const SECTOR_COLORS: Record<string, string> = {
  defense: '#1f6feb', semiconductors: '#bc8cff',
  energy: '#d29922', banking: '#3fb950', airlines: '#f85149',
};
const SECTOR_ICONS: Record<string, string> = {
  defense: '🛡️', semiconductors: '💻', energy: '⚡', banking: '🏦', airlines: '✈️',
};
const ALL_SECTORS = ['defense', 'energy', 'semiconductors', 'banking', 'airlines'];

function confLabel(conf: number): { text: string; emoji: string; color: string } {
  if (conf >= 0.80) return { text: 'Very High', emoji: '🟢', color: '#3fb950' };
  if (conf >= 0.65) return { text: 'High',      emoji: '🟢', color: '#3fb950' };
  if (conf >= 0.52) return { text: 'Moderate',  emoji: '🟡', color: '#d29922' };
  if (conf >= 0.35) return { text: 'Low',        emoji: '🟠', color: '#e8833a' };
  return               { text: 'Very Low',  emoji: '🔴', color: '#f85149' };
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const DarkTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: '#1c2128', border: '1px solid #30363d', padding: '10px 14px', borderRadius: 8, fontSize: 12 }}>
      <div style={{ fontWeight: 700, marginBottom: 6, color: '#e6edf3' }}>{label}</div>
      {payload.map((p: { name: string; value: number; color: string }) => (
        <div key={p.name} style={{ color: p.color, display: 'flex', justifyContent: 'space-between', gap: 16 }}>
          <span>{p.name}</span>
          <span style={{ fontWeight: 600 }}>{typeof p.value === 'number' ? p.value.toFixed(1) : p.value}</span>
        </div>
      ))}
    </div>
  );
};

function ConfBar({ value, color, label }: { value: number; color: string; label: string }) {
  return (
    <div style={{ marginBottom: 6 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
        <span style={{ fontSize: 10, color: '#8b949e' }}>{label}</span>
        <span style={{ fontSize: 11, fontWeight: 600, color }}>{(value * 100).toFixed(1)}%</span>
      </div>
      <div style={{ height: 4, background: '#21262d', borderRadius: 2, overflow: 'hidden' }}>
        <div style={{ width: `${Math.min(value * 100, 100)}%`, height: '100%', background: color, borderRadius: 2, transition: 'width 0.8s ease' }} />
      </div>
    </div>
  );
}

// ── AI Trading Guide ───────────────────────────────────────────────────────────
function TradingGuidePanel({
  allSectorScores, picks, rankingDate,
}: {
  allSectorScores: Record<string, SectorScore>;
  picks: Pick[];
  rankingDate: string;
}) {
  const [expanded, setExpanded] = useState(true);
  const upSectors   = ALL_SECTORS.filter(s => allSectorScores[s]?.direction === 'UP');
  const downSectors = ALL_SECTORS.filter(s => allSectorScores[s]?.direction !== 'UP');

  const WHY: Record<string, string> = {
    defense:        'Geopolitical tensions are elevated — defence companies tend to benefit when governments increase military spending.',
    energy:         'Global energy demand and supply disruption indicators suggest energy stocks may rise this week.',
    semiconductors: 'Tech trade flow data and AI demand signals are pointing upward for chip makers.',
    banking:        'Interest rate and credit market signals are favourable for banking stocks this week.',
    airlines:       'Travel demand indicators and fuel cost signals suggest a positive week for airline stocks.',
  };

  const buyGuides = upSectors.map(sec => {
    const score = allSectorScores[sec];
    const { text: cText, emoji: cEmoji } = confLabel(score.confidence);
    const sectorPicks = picks.filter(p => p.sector === sec).slice(0, 3);
    const tickers = sectorPicks.length > 0 ? sectorPicks.map(p => p.ticker) : score.top_tickers.slice(0, 3);
    return { sec, score, cText, cEmoji, tickers };
  });

  return (
    <div style={{ background: 'linear-gradient(135deg,#0d1117 0%,#161b22 100%)', border: '1px solid #30363d', borderTop: '3px solid #3fb950', borderRadius: 12, overflow: 'hidden' }}>
      <div style={{ padding: '16px 20px', cursor: 'pointer', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
        onClick={() => setExpanded(e => !e)}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <span style={{ fontSize: 22 }}>🤖</span>
          <div>
            <div style={{ fontWeight: 800, fontSize: 15, color: '#e6edf3' }}>AI Trading Guide</div>
            <div style={{ fontSize: 12, color: '#8b949e' }}>Plain-English buy/sell advice for {rankingDate} — no finance background needed</div>
          </div>
        </div>
        <span style={{ color: '#8b949e', fontSize: 18, transform: expanded ? 'rotate(180deg)' : 'none', transition: 'transform 0.2s' }}>▼</span>
      </div>

      {expanded && (
        <div style={{ padding: '0 20px 20px', display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ padding: '10px 14px', borderRadius: 8, fontSize: 11.5, background: 'rgba(255,193,7,0.08)', border: '1px solid rgba(255,193,7,0.2)', color: '#d29922', lineHeight: 1.6 }}>
            ⚠️ <strong>This is paper trading — no real money is used.</strong> These are AI predictions based on geopolitical signals, not financial advice.
          </div>

          <div style={{ padding: '14px 16px', borderRadius: 10, background: upSectors.length > 0 ? 'rgba(63,185,80,0.06)' : 'rgba(248,81,73,0.06)', border: `1px solid ${upSectors.length > 0 ? 'rgba(63,185,80,0.2)' : 'rgba(248,81,73,0.2)'}` }}>
            <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 8 }}>
              {upSectors.length > 0 ? `📊 ${upSectors.length} sector${upSectors.length > 1 ? 's' : ''} showing BUY signals today` : "📊 No strong buy signals right now"}
            </div>
            <div style={{ fontSize: 13, color: '#8b949e', lineHeight: 1.7 }}>
              {upSectors.length > 0
                ? <>Our AI analysed geopolitical news, economic indicators, and market data to find <strong style={{ color: '#e6edf3' }}>{upSectors.length} sector{upSectors.length > 1 ? 's worth buying' : ' worth buying'}</strong> this week. The other {downSectors.length} sector{downSectors.length !== 1 ? 's' : ''} don&apos;t have strong enough signals — sitting those out is the smart move.</>
                : <>Our AI scanned all sectors but didn&apos;t find strong enough signals. <strong style={{ color: '#e6edf3' }}>Staying in cash is a valid strategy.</strong> Try refreshing the pipeline or checking a historical date above.</>}
            </div>
          </div>

          {buyGuides.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ fontWeight: 700, fontSize: 13, color: '#3fb950' }}>✅ BUY — These sectors look good right now</div>
              {buyGuides.map(({ sec, score, cText, cEmoji, tickers }) => (
                <div key={sec} style={{ padding: '14px 16px', borderRadius: 10, background: 'rgba(63,185,80,0.06)', border: '1px solid rgba(63,185,80,0.2)' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                    <span style={{ fontSize: 20 }}>{SECTOR_ICONS[sec]}</span>
                    <div>
                      <span style={{ fontWeight: 800, fontSize: 14, textTransform: 'capitalize', color: SECTOR_COLORS[sec] }}>{sec}</span>
                      <span style={{ marginLeft: 8, fontSize: 11, color: '#8b949e' }}>{cEmoji} {cText} confidence ({(score.confidence * 100).toFixed(0)}%)</span>
                    </div>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 10 }}>
                    {[
                      { icon: '🛒', lbl: 'What to buy',       main: tickers.join(', '),  sub: 'Top-ranked stocks in this sector' },
                      { icon: '💰', lbl: 'How much',           main: '$500 per stock',    sub: 'Paper trading default (no real money)' },
                      { icon: '📅', lbl: 'When to buy',        main: 'Next market open',  sub: 'US hours: Mon–Fri 9:30am–4pm ET' },
                      { icon: '⏱️', lbl: 'How long to hold',   main: '~7 days',           sub: 'Model predicts 7-day horizon · auto-closes' },
                    ].map(item => (
                      <div key={item.lbl} style={{ padding: '10px 12px', background: '#0d1117', borderRadius: 8, border: '1px solid #21262d' }}>
                        <div style={{ fontSize: 10, color: '#8b949e', marginBottom: 4 }}>{item.icon} {item.lbl}</div>
                        <div style={{ fontWeight: 700, fontSize: 13 }}>{item.main}</div>
                        <div style={{ fontSize: 11, color: '#8b949e', marginTop: 2 }}>{item.sub}</div>
                      </div>
                    ))}
                  </div>
                  <div style={{ padding: '10px 12px', background: '#0d1117', borderRadius: 8, border: '1px solid #21262d', fontSize: 12, lineHeight: 1.6 }}>
                    <span style={{ color: '#8b949e' }}>📝 Why: </span>
                    <span style={{ color: '#e6edf3' }}>{WHY[sec]}</span>
                  </div>
                </div>
              ))}
            </div>
          )}

          {downSectors.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ fontWeight: 700, fontSize: 13, color: '#8b949e' }}>⏸️ HOLD / AVOID — Not enough signal this week</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill,minmax(200px,1fr))', gap: 10 }}>
                {downSectors.map(sec => {
                  const score = allSectorScores[sec];
                  const { text: cText, color: cColor } = confLabel(score?.confidence ?? 0);
                  return (
                    <div key={sec} style={{ padding: '12px 14px', borderRadius: 10, opacity: 0.75, background: 'rgba(139,148,158,0.05)', border: '1px solid rgba(139,148,158,0.15)' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                        <span style={{ fontSize: 16 }}>{SECTOR_ICONS[sec]}</span>
                        <span style={{ fontWeight: 700, fontSize: 12, textTransform: 'capitalize', color: '#8b949e' }}>{sec}</span>
                        <span style={{ marginLeft: 'auto', fontSize: 10, color: cColor }}>{cText} ({((score?.confidence ?? 0) * 100).toFixed(0)}%)</span>
                      </div>
                      <div style={{ fontSize: 11, color: '#6e7681', lineHeight: 1.5 }}>Model isn&apos;t confident enough for {sec} right now. Sitting out is the smart move.</div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div style={{ padding: '12px 16px', borderRadius: 10, background: 'rgba(31,111,235,0.06)', border: '1px solid rgba(31,111,235,0.15)' }}>
            <div style={{ fontWeight: 700, fontSize: 13, color: '#1f6feb', marginBottom: 8 }}>🚪 When to Sell</div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: 12, color: '#8b949e' }}>
              <div>✅ <strong style={{ color: '#e6edf3' }}>After 7 days</strong> — positions auto-close. Matches the model&apos;s prediction window.</div>
              <div>⚠️ <strong style={{ color: '#e6edf3' }}>If you lose 5%+</strong> — cut the loss early. Don&apos;t hold hoping for recovery.</div>
              <div>📰 <strong style={{ color: '#e6edf3' }}>On major news</strong> — if a geopolitical shock hits, refresh the pipeline to re-rank.</div>
              <div>🔁 <strong style={{ color: '#e6edf3' }}>Next refresh</strong> — if the sector drops off the BUY list, consider exiting.</div>
            </div>
          </div>

          <div style={{ fontSize: 11.5, color: '#6e7681', lineHeight: 1.6, fontStyle: 'italic' }}>
            💡 New to investing? Think of this like a weather forecast — the model says &quot;90% chance of rain&quot; so you bring an umbrella. It doesn&apos;t guarantee rain, but it&apos;s better than guessing. Always start small and never invest money you can&apos;t afford to lose.
          </div>
        </div>
      )}
    </div>
  );
}

// ── All sectors grid ──────────────────────────────────────────────────────────
function AllSectorsGrid({
  allSectorScores, picks, selectedSector, setSelectedSector, setSelectedPick,
}: {
  allSectorScores: Record<string, SectorScore>;
  picks: Pick[];
  selectedSector: string | null;
  setSelectedSector: (s: string | null) => void;
  setSelectedPick: (p: Pick | null) => void;
}) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill,minmax(260px,1fr))', gap: 14, alignContent: 'start' }}>
      {ALL_SECTORS.map(sector => {
        const color  = SECTOR_COLORS[sector];
        const icon   = SECTOR_ICONS[sector];
        const score: SectorScore = allSectorScores[sector] ?? { confidence: 0, direction: 'DOWN', top_tickers: [] };
        const isUp   = score.direction === 'UP';
        const sectorPicks = picks.filter(p => p.sector === sector);
        const tickers = sectorPicks.length > 0 ? sectorPicks.map(p => p.ticker) : score.top_tickers;
        const isActive = selectedSector === sector;
        const { text: cText } = confLabel(score.confidence);

        return (
          <div key={sector}
            onClick={() => { setSelectedSector(isActive ? null : sector); setSelectedPick(sectorPicks[0] ?? null); }}
            style={{
              background: '#161b22', borderRadius: 12, overflow: 'hidden', cursor: 'pointer',
              border: `1px solid ${isActive ? color : '#30363d'}`,
              borderTop: `3px solid ${isUp ? color : '#30363d'}`,
              boxShadow: isActive ? `0 0 0 1px ${color}40,0 8px 24px rgba(0,0,0,0.3)` : 'none',
              transition: 'all 0.2s', transform: isActive ? 'translateY(-2px)' : 'none', opacity: isUp ? 1 : 0.72,
            }}>
            <div style={{ padding: '14px 16px 10px', borderBottom: '1px solid #21262d' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontSize: 18 }}>{icon}</span>
                  <span style={{ fontWeight: 700, fontSize: 14, textTransform: 'capitalize', color: isUp ? '#e6edf3' : '#8b949e' }}>{sector}</span>
                </div>
                <span style={{ padding: '2px 8px', borderRadius: 20, fontSize: 11, fontWeight: 700, background: isUp ? 'rgba(63,185,80,0.12)' : 'rgba(139,148,158,0.1)', color: isUp ? '#3fb950' : '#8b949e', border: `1px solid ${isUp ? 'rgba(63,185,80,0.3)' : 'rgba(139,148,158,0.2)'}` }}>{isUp ? '▲ BUY' : '▼ HOLD'}</span>
              </div>
              <ConfBar value={score.confidence} color={isUp ? color : '#484f58'} label="Model Confidence" />
              <div style={{ display: 'flex', gap: 16, marginTop: 8 }}>
                <div><div style={{ fontSize: 10, color: '#8b949e' }}>Signal</div><div style={{ fontSize: 12, fontWeight: 700, color: isUp ? '#3fb950' : '#8b949e' }}>{cText}</div></div>
                <div><div style={{ fontSize: 10, color: '#8b949e' }}>Top Pick</div><div style={{ fontSize: 12, fontWeight: 700, color: isUp ? '#e6edf3' : '#8b949e' }}>{tickers[0] ?? '—'}</div></div>
                <div>
                  <div style={{ fontSize: 10, color: '#8b949e' }}>{isUp ? 'Avg Excess' : 'Stocks'}</div>
                  <div style={{ fontSize: 12, fontWeight: 700, color: '#8b949e' }}>
                    {isUp ? `${(score.avg_excess_return ?? 0) >= 0 ? '+' : ''}${((score.avg_excess_return ?? 0) * 100).toFixed(1)}%` : tickers.length}
                  </div>
                </div>
              </div>
            </div>
            <div>
              {tickers.slice(0, isUp ? 5 : 3).map((ticker, i) => {
                const p = sectorPicks.find(pk => pk.ticker === ticker);
                return (
                  <div key={ticker}
                    onClick={e => { e.stopPropagation(); if (p) { setSelectedPick(p); setSelectedSector(sector); } }}
                    style={{ padding: '7px 16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: i < (isUp ? 4 : 2) ? '1px solid #21262d' : 'none', transition: 'background 0.15s' }}
                    onMouseEnter={e => { (e.currentTarget as HTMLElement).style.background = '#1c2128'; }}
                    onMouseLeave={e => { (e.currentTarget as HTMLElement).style.background = 'transparent'; }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span style={{ width: 18, height: 18, borderRadius: '50%', background: i === 0 && isUp ? color : '#21262d', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 9, color: i === 0 && isUp ? '#fff' : '#8b949e', fontWeight: 700, flexShrink: 0 }}>{i + 1}</span>
                      <span style={{ fontWeight: i === 0 ? 700 : 400, fontSize: 12, color: isUp ? '#e6edf3' : '#8b949e' }}>{ticker}</span>
                    </div>
                    {p
                      ? <span style={{ fontSize: 11, color: (p.return_7d ?? 0) >= 0 ? '#3fb950' : '#f85149' }}>{p.return_7d != null ? `${p.return_7d >= 0 ? '+' : ''}${(p.return_7d * 100).toFixed(1)}%` : '—'}</span>
                      : <span style={{ fontSize: 10, color: '#484f58' }}>—</span>}
                  </div>
                );
              })}
              {!isUp && <div style={{ padding: '8px 16px', fontSize: 10, color: '#484f58', fontStyle: 'italic' }}>Not recommended this week</div>}
            </div>
          </div>
        );
      })}
    </div>
  );
}

// ── Main component ─────────────────────────────────────────────────────────────
export function PredictionsTab({ data }: { data: DashboardData }) {
  const [selectedSector, setSelectedSector] = useState<string | null>(null);
  const [selectedPick, setSelectedPick]     = useState<Pick | null>(null);

  const backtestDates = useMemo(() =>
    [...new Set(data.backtest.map(r => r.date))].sort()
  , [data.backtest]);

  const [selectedDate, setSelectedDate] = useState<string>('live');
  const isLive = selectedDate === 'live';

  const activePicks: Pick[] = useMemo(() => {
    if (isLive) return data.latest_picks;
    return data.backtest
      .filter(r => r.date === selectedDate)
      .map(r => ({
        date: r.date, sector: r.sector, ticker: r.ticker,
        composite_score: r.composite_score, ensemble_confidence: r.ensemble_confidence,
        return_3d: r.return_3d, return_7d: r.return_7d,
        forward_return: r.forward_return, benchmark_return: r.benchmark_return,
        excess_return: r.excess_return, shap_drivers: [],
      }));
  }, [selectedDate, isLive, data.latest_picks, data.backtest]);

  const activeSectorScores: Record<string, SectorScore> = useMemo(() => {
    if (isLive) return data.all_sector_scores ?? {};
    const rows = data.backtest.filter(r => r.date === selectedDate);
    const result: Record<string, SectorScore> = {};
    for (const sec of ALL_SECTORS) {
      const secRows = rows.filter(r => r.sector === sec);
      if (!secRows.length) { result[sec] = { confidence: 0, direction: 'DOWN', top_tickers: [] }; continue; }
      const conf = secRows[0].ensemble_confidence;
      result[sec] = {
        confidence: conf, direction: conf >= 0.45 ? 'UP' : 'DOWN',
        top_tickers: secRows.map(r => r.ticker).slice(0, 5),
        avg_excess_return: secRows.reduce((a, r) => a + r.excess_return, 0) / secRows.length,
      };
    }
    return result;
  }, [selectedDate, isLive, data.backtest, data.all_sector_scores]);

  const grouped = useMemo(() => {
    const g: Record<string, Pick[]> = {};
    for (const p of activePicks) { if (!g[p.sector]) g[p.sector] = []; g[p.sector].push(p); }
    return g;
  }, [activePicks]);

  const latestBriefing = data.briefings[data.briefings.length - 1];
  const allPicksSorted = [...activePicks].sort((a, b) => b.composite_score - a.composite_score);
  const activeDate     = isLive ? data.latest_ranking_date : selectedDate;

  const sectorConfData = ALL_SECTORS.map(s => ({
    sector: s.slice(0, 4).toUpperCase(),
    confidence: +((activeSectorScores[s]?.confidence ?? 0) * 100).toFixed(1),
    color: activeSectorScores[s]?.direction === 'UP' ? SECTOR_COLORS[s] : '#484f58',
    isUp:  activeSectorScores[s]?.direction === 'UP',
  }));

  const radarData = selectedPick ? [
    { metric: 'Score',      value: +selectedPick.composite_score.toFixed(3) * 100 },
    { metric: 'Confidence', value: +selectedPick.ensemble_confidence.toFixed(3) * 100 },
    { metric: '7d Return',  value: Math.max(0, selectedPick.return_7d * 100 + 10) },
    { metric: '3d Return',  value: Math.max(0, selectedPick.return_3d * 100 + 10) },
    { metric: 'Excess',     value: Math.max(0, selectedPick.excess_return * 100 + 10) },
  ] : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>

      {/* Date Selector */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap', padding: '12px 18px', background: '#161b22', border: '1px solid #30363d', borderRadius: 10 }}>
        <span style={{ fontSize: 13, fontWeight: 700, color: '#8b949e', whiteSpace: 'nowrap' }}>📅 View predictions for:</span>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button onClick={() => { setSelectedDate('live'); setSelectedSector(null); setSelectedPick(null); }}
            style={{ padding: '5px 14px', borderRadius: 20, fontSize: 12, fontWeight: 700, background: isLive ? '#1f6feb' : '#21262d', color: isLive ? '#fff' : '#8b949e', border: `1px solid ${isLive ? '#1f6feb' : '#30363d'}`, cursor: 'pointer' }}>
            ⚡ Today (Live)
          </button>
          {backtestDates.map(d => (
            <button key={d} onClick={() => { setSelectedDate(d); setSelectedSector(null); setSelectedPick(null); }}
              style={{ padding: '5px 12px', borderRadius: 20, fontSize: 11, fontWeight: 600, background: selectedDate === d ? '#21262d' : 'transparent', color: selectedDate === d ? '#e6edf3' : '#8b949e', border: `1px solid ${selectedDate === d ? '#484f58' : '#21262d'}`, cursor: 'pointer' }}>
              {d.slice(5)}
            </button>
          ))}
        </div>
        {!isLive && (
          <span style={{ marginLeft: 'auto', fontSize: 11, padding: '3px 10px', borderRadius: 8, background: 'rgba(210,153,34,0.12)', color: '#d29922', border: '1px solid rgba(210,153,34,0.25)' }}>
            📜 Historical — {selectedDate}
          </span>
        )}
      </div>

      {/* Risk Banner */}
      {latestBriefing && isLive && (
        <div style={{ padding: '12px 18px', borderRadius: 10, background: latestBriefing.risk_level === 'High' ? 'rgba(248,81,73,0.08)' : 'rgba(210,153,34,0.08)', border: `1px solid ${latestBriefing.risk_level === 'High' ? 'rgba(248,81,73,0.3)' : 'rgba(210,153,34,0.3)'}`, display: 'flex', alignItems: 'center', gap: 14 }}>
          <span style={{ fontSize: 22 }}>{latestBriefing.risk_level === 'High' ? '🔴' : '🟡'}</span>
          <div style={{ flex: 1 }}>
            <span style={{ fontWeight: 700, fontSize: 13 }}>Geopolitical Risk: </span>
            <span style={{ color: latestBriefing.risk_level === 'High' ? '#f85149' : '#d29922', fontWeight: 700 }}>{latestBriefing.risk_level}</span>
            <span style={{ color: '#8b949e', fontSize: 12, marginLeft: 8 }}>— {latestBriefing.date}</span>
            <div style={{ fontSize: 12, color: '#8b949e', marginTop: 2 }}>{latestBriefing.risk_reason}</div>
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', flexShrink: 0 }}>Ranking date: {data.latest_ranking_date}</div>
        </div>
      )}

      {/* All Sector Confidence */}
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '18px 22px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
          <div>
            <div style={{ fontWeight: 700, fontSize: 14 }}>All Sector Confidence</div>
            <div style={{ fontSize: 11, color: '#8b949e', marginTop: 2 }}>{activeDate} · Coloured = BUY signal (≥52%) · Grey = no signal this week</div>
          </div>
          <AiExplainButton chartId="All sector confidence" chartContext={`All 5 sector confidence for ${activeDate}: ${sectorConfData.map(s => `${s.sector} ${s.confidence}% (${s.isUp ? 'BUY' : 'HOLD'})`).join(', ')}. Sectors above 52% threshold have a BUY signal.`} />
        </div>
        <ResponsiveContainer width="100%" height={155}>
          <BarChart data={sectorConfData} layout="vertical">
            <CartesianGrid strokeDasharray="3 3" stroke="#21262d" horizontal={false} />
            <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 10, fill: '#8b949e' }} tickFormatter={v => `${v}%`} />
            <YAxis type="category" dataKey="sector" tick={{ fontSize: 12, fill: '#e6edf3', fontWeight: 600 }} width={50} />
            <Tooltip content={<DarkTooltip />} />
            <Bar dataKey="confidence" name="Confidence %" radius={[0, 6, 6, 0]} barSize={20}>
              {sectorConfData.map((entry, i) => <Cell key={i} fill={entry.color} opacity={entry.isUp ? 1 : 0.45} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 4, fontSize: 10.5, color: '#8b949e' }}>
          <span style={{ display: 'inline-block', width: 20, height: 2, background: '#484f58', borderRadius: 1, verticalAlign: 'middle' }} />
          <span>52% signal threshold — sectors above this get BUY signals</span>
        </div>
      </div>

      {/* AI Trading Guide */}
      {Object.keys(activeSectorScores).length > 0 && (
        <TradingGuidePanel allSectorScores={activeSectorScores} picks={activePicks} rankingDate={activeDate} />
      )}

      {/* Main grid */}
      <div style={{ display: 'grid', gridTemplateColumns: selectedSector && selectedPick ? '1fr 380px' : '1fr', gap: 16, transition: 'all 0.3s' }}>
        <AllSectorsGrid allSectorScores={activeSectorScores} picks={activePicks} selectedSector={selectedSector} setSelectedSector={setSelectedSector} setSelectedPick={setSelectedPick} />

        {selectedSector && selectedPick && (
          <div style={{ background: '#161b22', border: `1px solid ${SECTOR_COLORS[selectedSector]}`, borderRadius: 12, padding: '20px', alignSelf: 'start', position: 'sticky', top: 0 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
              <div>
                <div style={{ fontSize: 22, fontWeight: 800, color: SECTOR_COLORS[selectedSector] }}>{selectedPick.ticker}</div>
                <div style={{ fontSize: 12, color: '#8b949e', textTransform: 'capitalize' }}>{selectedSector}</div>
              </div>
              <button onClick={() => { setSelectedSector(null); setSelectedPick(null); }}
                style={{ background: '#21262d', border: 'none', color: '#8b949e', borderRadius: 6, padding: '4px 8px', cursor: 'pointer', fontSize: 14 }}>✕</button>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 16 }}>
              {[
                { label: 'Composite Score', value: selectedPick.composite_score.toFixed(3), color: SECTOR_COLORS[selectedSector] },
                { label: 'Model Confidence', value: `${(selectedPick.ensemble_confidence * 100).toFixed(1)}%`, color: '#1f6feb' },
                { label: '3d Return', value: `${selectedPick.return_3d >= 0 ? '+' : ''}${(selectedPick.return_3d * 100).toFixed(1)}%`, color: selectedPick.return_3d >= 0 ? '#3fb950' : '#f85149' },
                { label: '7d Return', value: `${selectedPick.return_7d >= 0 ? '+' : ''}${(selectedPick.return_7d * 100).toFixed(1)}%`, color: selectedPick.return_7d >= 0 ? '#3fb950' : '#f85149' },
                { label: 'Excess Return', value: `${selectedPick.excess_return >= 0 ? '+' : ''}${(selectedPick.excess_return * 100).toFixed(1)}%`, color: selectedPick.excess_return >= 0 ? '#3fb950' : '#f85149' },
                { label: 'Benchmark', value: selectedPick.benchmark_return != null ? `${(selectedPick.benchmark_return * 100).toFixed(1)}%` : '—', color: '#8b949e' },
              ].map(item => (
                <div key={item.label} style={{ padding: '10px 12px', background: '#0d1117', borderRadius: 8, border: '1px solid #21262d' }}>
                  <div style={{ fontSize: 10, color: '#8b949e', marginBottom: 3 }}>{item.label}</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: item.color }}>{item.value}</div>
                </div>
              ))}
            </div>

            <div style={{ marginBottom: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <div style={{ fontSize: 12, color: '#8b949e' }}>Signal breakdown</div>
                <AiExplainButton chartId={`${selectedPick.ticker} signal radar`} chartContext={`Radar for ${selectedPick.ticker} (${selectedSector}): score ${selectedPick.composite_score.toFixed(3)}, conf ${(selectedPick.ensemble_confidence*100).toFixed(1)}%, 7d ${(selectedPick.return_7d*100).toFixed(1)}%, excess ${(selectedPick.excess_return*100).toFixed(1)}%.`} />
              </div>
              <ResponsiveContainer width="100%" height={180}>
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#30363d" />
                  <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: '#8b949e' }} />
                  <Radar name={selectedPick.ticker} dataKey="value" stroke={SECTOR_COLORS[selectedSector]} fill={SECTOR_COLORS[selectedSector]} fillOpacity={0.2} strokeWidth={2} />
                </RadarChart>
              </ResponsiveContainer>
            </div>

            {selectedPick.shap_drivers && selectedPick.shap_drivers.length > 0 && (
              <div style={{ marginBottom: 16 }}>
                <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 8 }}>Top prediction drivers (SHAP)</div>
                {selectedPick.shap_drivers.map((d, i) => {
                  const maxAbs = Math.max(...selectedPick.shap_drivers!.map(x => Math.abs(x.value)));
                  const pct = maxAbs > 0 ? Math.abs(d.value) / maxAbs * 100 : 0;
                  const isPos = d.value > 0;
                  return (
                    <div key={i} style={{ marginBottom: 5 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }}>
                        <span style={{ fontSize: 10, color: '#8b949e', maxWidth: '75%', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{d.direction} {d.feature.replace(/_/g, ' ')}</span>
                        <span style={{ fontSize: 10, fontWeight: 700, color: isPos ? '#3fb950' : '#f85149' }}>{isPos ? '+' : ''}{d.value.toFixed(3)}</span>
                      </div>
                      <div style={{ height: 5, background: '#21262d', borderRadius: 3, overflow: 'hidden' }}>
                        <div style={{ height: '100%', width: `${pct}%`, background: isPos ? '#238636' : '#da3633', borderRadius: 3 }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {grouped[selectedSector] && grouped[selectedSector].length > 0 && (
              <>
                <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 8 }}>All {selectedSector} picks</div>
                {grouped[selectedSector].map((p, i) => (
                  <div key={p.ticker} onClick={() => setSelectedPick(p)}
                    style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 8px', borderRadius: 6, cursor: 'pointer', marginBottom: 4, background: selectedPick.ticker === p.ticker ? '#21262d' : 'transparent', transition: 'background 0.15s' }}
                    onMouseEnter={e => { if (selectedPick.ticker !== p.ticker) (e.currentTarget as HTMLElement).style.background = '#1c2128'; }}
                    onMouseLeave={e => { if (selectedPick.ticker !== p.ticker) (e.currentTarget as HTMLElement).style.background = 'transparent'; }}>
                    <span style={{ fontWeight: i === 0 ? 700 : 400, fontSize: 13 }}>#{i + 1} {p.ticker}</span>
                    <span style={{ fontSize: 12, color: p.excess_return >= 0 ? '#3fb950' : '#f85149', fontWeight: 600 }}>{p.excess_return >= 0 ? '+' : ''}{(p.excess_return * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </>
            )}
          </div>
        )}
      </div>

      {/* Ranked table */}
      {allPicksSorted.length > 0 && (
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '16px 20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
            <div>
              <div style={{ fontWeight: 700, fontSize: 14 }}>All Picks — Ranked by Score</div>
              <div style={{ fontSize: 11, color: '#8b949e', marginTop: 2 }}>{activeDate} · {isLive ? 'Live predictions' : 'Historical backtest'}</div>
            </div>
            <AiExplainButton chartId="Ranked picks table" chartContext={`${allPicksSorted.length} picks for ${activeDate}. Top: ${allPicksSorted[0]?.ticker} (${allPicksSorted[0]?.sector}) score ${allPicksSorted[0]?.composite_score.toFixed(3)}, conf ${(allPicksSorted[0]?.ensemble_confidence*100).toFixed(1)}%.`} />
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
              <thead>
                <tr style={{ borderBottom: '1px solid #30363d' }}>
                  {['Rank','Ticker','Sector','Score','Confidence','3d Return','7d Return','Excess vs S&P'].map(h => (
                    <th key={h} style={{ padding: '8px 12px', textAlign: 'left', fontSize: 11, color: '#8b949e', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 600 }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {allPicksSorted.map((p, i) => (
                  <tr key={`${p.ticker}-${i}`} onClick={() => { setSelectedSector(p.sector); setSelectedPick(p); }}
                    style={{ borderBottom: '1px solid #21262d', cursor: 'pointer' }}
                    onMouseEnter={e => { (e.currentTarget as HTMLElement).style.background = '#1c2128'; }}
                    onMouseLeave={e => { (e.currentTarget as HTMLElement).style.background = 'transparent'; }}>
                    <td style={{ padding: '8px 12px', color: '#8b949e' }}>{i + 1}</td>
                    <td style={{ padding: '8px 12px', fontWeight: 700 }}>{p.ticker}</td>
                    <td style={{ padding: '8px 12px' }}><span style={{ color: SECTOR_COLORS[p.sector], fontSize: 12, fontWeight: 600, textTransform: 'capitalize' }}>{p.sector}</span></td>
                    <td style={{ padding: '8px 12px', fontWeight: 600 }}>{p.composite_score.toFixed(3)}</td>
                    <td style={{ padding: '8px 12px' }}>{(p.ensemble_confidence * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px', color: p.return_3d >= 0 ? '#3fb950' : '#f85149', fontWeight: 600 }}>{p.return_3d >= 0 ? '+' : ''}{(p.return_3d * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px', color: p.return_7d >= 0 ? '#3fb950' : '#f85149', fontWeight: 600 }}>{p.return_7d >= 0 ? '+' : ''}{(p.return_7d * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px', color: p.excess_return >= 0 ? '#3fb950' : '#f85149', fontWeight: 600 }}>{p.excess_return >= 0 ? '+' : ''}{(p.excess_return * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
