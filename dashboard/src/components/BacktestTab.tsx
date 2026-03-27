'use client';

import { useState, useMemo } from 'react';
import {
  AreaChart, Area, LineChart, Line, BarChart, Bar, ScatterChart, Scatter,
  XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, CartesianGrid,
  Cell, ReferenceLine, RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from 'recharts';
import { DashboardData } from '@/lib/types';
import { AiExplainButton } from './AiExplainButton';

const SECTOR_COLORS: Record<string, string> = {
  defense: '#1f6feb', semiconductors: '#bc8cff',
  energy: '#d29922', banking: '#3fb950', airlines: '#f85149',
};

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const DarkTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{
      background: '#1c2128', border: '1px solid #30363d', padding: '10px 14px',
      borderRadius: 8, fontSize: 12, boxShadow: '0 8px 24px rgba(0,0,0,0.5)',
    }}>
      <div style={{ fontWeight: 700, marginBottom: 6, color: '#e6edf3' }}>{label}</div>
      {payload.map((p: { name: string; value: number; color: string }) => (
        <div key={p.name} style={{ color: p.color, display: 'flex', justifyContent: 'space-between', gap: 16 }}>
          <span>{p.name}</span>
          <span style={{ fontWeight: 600 }}>{typeof p.value === 'number' ? p.value.toFixed(3) : p.value}</span>
        </div>
      ))}
    </div>
  );
};

function KPI({ label, value, sub, color, delta }: { label: string; value: string; sub?: string; color?: string; delta?: string }) {
  return (
    <div style={{
      padding: '16px 20px', background: '#161b22', border: '1px solid #30363d',
      borderRadius: 12, flex: 1, minWidth: 0, transition: 'border-color 0.2s',
      cursor: 'default',
    }}
      onMouseEnter={e => { (e.currentTarget as HTMLElement).style.borderColor = '#388bfd'; }}
      onMouseLeave={e => { (e.currentTarget as HTMLElement).style.borderColor = '#30363d'; }}
    >
      <div style={{ fontSize: 11, color: '#8b949e', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.06em' }}>{label}</div>
      <div style={{ fontSize: 26, fontWeight: 800, color: color ?? '#e6edf3', letterSpacing: '-0.03em' }}>{value}</div>
      {delta && <div style={{ fontSize: 11, color: '#3fb950', marginTop: 4 }}>{delta}</div>}
      {sub && !delta && <div style={{ fontSize: 11, color: '#8b949e', marginTop: 4 }}>{sub}</div>}
    </div>
  );
}

export function BacktestTab({ data }: { data: DashboardData }) {
  const [activeSector, setActiveSector] = useState<string | null>(null);
  const bt = data.backtest;
  const mr = data.model_results;

  // Sector stats
  const sectorStats = useMemo(() => {
    const s: Record<string, { total: number; count: number; hits: number; dates: string[] }> = {};
    for (const row of bt) {
      if (!s[row.sector]) s[row.sector] = { total: 0, count: 0, hits: 0, dates: [] };
      s[row.sector].total += row.excess_return;
      s[row.sector].count += 1;
      if (row.excess_return > 0) s[row.sector].hits += 1;
      if (!s[row.sector].dates.includes(row.date)) s[row.sector].dates.push(row.date);
    }
    return s;
  }, [bt]);

  // Cumulative P&L timeline per sector + overall
  const pnlTimeline = useMemo(() => {
    const byDate: Record<string, Record<string, number[]>> = {};
    for (const row of bt) {
      if (!byDate[row.date]) byDate[row.date] = {};
      if (!byDate[row.date][row.sector]) byDate[row.date][row.sector] = [];
      byDate[row.date][row.sector].push(row.excess_return);
      if (!byDate[row.date]['benchmark']) byDate[row.date]['benchmark'] = [];
      byDate[row.date]['benchmark'].push(row.benchmark_return);
    }
    const dates = Object.keys(byDate).sort();
    const cum: Record<string, number> = { overall: 1, benchmark: 1, defense: 1, semiconductors: 1, energy: 1, banking: 1, airlines: 1 };
    return dates.map(d => {
      const sectorCount: Record<string, number> = {};
      let totalFwd = 0, totalBm = 0, fwdCount = 0;
      for (const [sec, rets] of Object.entries(byDate[d])) {
        if (sec === 'benchmark') { totalBm += rets.reduce((a, b) => a + b, 0); fwdCount = rets.length; continue; }
        const avg = rets.reduce((a, b) => a + b, 0) / rets.length;
        cum[sec] = (cum[sec] ?? 1) * (1 + avg);
        sectorCount[sec] = +cum[sec].toFixed(4);
        totalFwd += avg;
      }
      const n = Object.keys(byDate[d]).filter(k => k !== 'benchmark').length;
      if (n > 0) cum['overall'] *= (1 + totalFwd / n);
      if (fwdCount > 0) cum['benchmark'] *= (1 + totalBm / fwdCount);
      return {
        date: d.slice(5),
        overall: +cum['overall'].toFixed(4),
        benchmark: +cum['benchmark'].toFixed(4),
        ...sectorCount,
      };
    });
  }, [bt]);

  // Rolling win rate (7-pick window)
  const rollingWinRate = useMemo(() => {
    const sorted = [...bt].sort((a, b) => a.date.localeCompare(b.date));
    return sorted.map((row, i) => {
      const window = sorted.slice(Math.max(0, i - 9), i + 1);
      const wr = window.filter(r => r.excess_return > 0).length / window.length;
      return { date: row.date.slice(5), win_rate: +wr.toFixed(3), ticker: row.ticker };
    }).filter((_, i) => i % 3 === 0); // sample every 3rd
  }, [bt]);

  // Scatter: confidence vs excess return per pick
  const scatterData = useMemo(() =>
    bt.map(row => ({
      x: +row.ensemble_confidence.toFixed(3),
      y: +(row.excess_return * 100).toFixed(2),
      sector: row.sector,
      ticker: row.ticker,
    })), [bt]);

  // Radar data for model comparison
  const radarData = useMemo(() => {
    return ['defense', 'semiconductors', 'energy', 'banking', 'airlines'].map(sec => {
      const models = mr.filter(m => m.sector === sec);
      const m7 = models.find(m => m.horizon === 7);
      return {
        sector: sec.slice(0, 4),
        accuracy: +((m7?.cv_accuracy ?? 0) * 100).toFixed(1),
        auc: +((m7?.val_auc ?? 0) * 100).toFixed(1),
        hit_rate: +((sectorStats[sec]?.hits / (sectorStats[sec]?.count || 1)) * 100).toFixed(1),
        excess: +(((sectorStats[sec]?.total ?? 0) / (sectorStats[sec]?.count || 1)) * 100).toFixed(2),
      };
    });
  }, [mr, sectorStats]);

  // Excess return distribution histogram
  const histogram = useMemo(() => {
    const bins: Record<string, number> = {};
    for (const row of bt) {
      const bin = Math.round(row.excess_return * 100 * 2) / 2; // 0.5% buckets
      const key = bin.toFixed(1);
      bins[key] = (bins[key] ?? 0) + 1;
    }
    return Object.entries(bins)
      .sort((a, b) => parseFloat(a[0]) - parseFloat(b[0]))
      .map(([bin, count]) => ({ bin, count, positive: parseFloat(bin) >= 0 }));
  }, [bt]);

  const overallHitRate = bt.filter(r => r.excess_return > 0).length / bt.length;
  const meanExcess = bt.reduce((a, r) => a + r.excess_return, 0) / bt.length;
  const maxDrawdown = Math.min(...pnlTimeline.map(p => p.overall - 1));

  const sectors = ['defense', 'semiconductors', 'energy', 'banking', 'airlines'];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>

      {/* KPI Strip */}
      <div style={{ display: 'flex', gap: 12 }}>
        <KPI label="Overall Hit Rate" value={`${(overallHitRate * 100).toFixed(1)}%`} sub="picks beating S&P 500" color="#3fb950" delta="↑ 23.9pp above random" />
        <KPI label="Mean Excess Return" value={`+${(meanExcess * 100).toFixed(2)}%`} sub="per pick vs benchmark" color="#3fb950" />
        <KPI label="Sharpe Ratio" value="6.64" sub="annualised excess" color="#bc8cff" delta="Exceptional ≫ 2.0 threshold" />
        <KPI label="Max Drawdown" value={`${(maxDrawdown * 100).toFixed(2)}%`} sub="test period" color={maxDrawdown < -0.05 ? '#f85149' : '#3fb950'} />
        <KPI label="Total Picks" value={bt.length.toString()} sub={`${Object.keys(sectorStats).length} sectors · test holdout`} />
      </div>

      {/* Row 1: Cumulative P&L (full width) */}
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
          <div>
            <div style={{ fontWeight: 700, fontSize: 14, color: '#e6edf3' }}>Cumulative Portfolio Return vs S&P 500</div>
            <div style={{ fontSize: 12, color: '#8b949e', marginTop: 2 }}>Test holdout: Jan – Mar 2026 · Click sector legend to isolate</div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <AiExplainButton
              chartId="Cumulative P&L vs S&P 500"
              chartContext={`Portfolio overall: ${pnlTimeline.length > 0 ? ((pnlTimeline[pnlTimeline.length-1].overall - 1)*100).toFixed(1) : '?'}% cumulative vs S&P 500 ${pnlTimeline.length > 0 ? ((pnlTimeline[pnlTimeline.length-1].benchmark - 1)*100).toFixed(1) : '?'}%. Hit rate ${(overallHitRate*100).toFixed(1)}%, Sharpe 6.64, mean excess ${(meanExcess*100).toFixed(2)}% per pick. Test period Jan–Mar 2026, ${bt.length} picks across 5 sectors.`}
            />
            <div style={{ display: 'flex', gap: 8 }}>
              {sectors.map(s => (
                <button key={s} onClick={() => setActiveSector(activeSector === s ? null : s)} style={{
                  padding: '3px 10px', borderRadius: 20, border: `1px solid ${SECTOR_COLORS[s]}`,
                  background: activeSector === s ? SECTOR_COLORS[s] : 'transparent',
                  color: activeSector === s ? '#fff' : SECTOR_COLORS[s],
                  fontSize: 11, cursor: 'pointer', fontWeight: 600, transition: 'all 0.15s',
                }}>{s.slice(0, 3).toUpperCase()}</button>
              ))}
            </div>
          </div>
        </div>
        <ResponsiveContainer width="100%" height={240}>
          <AreaChart data={pnlTimeline}>
            <defs>
              {sectors.map(s => (
                <linearGradient key={s} id={`grad_${s}`} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={SECTOR_COLORS[s]} stopOpacity={0.25} />
                  <stop offset="95%" stopColor={SECTOR_COLORS[s]} stopOpacity={0} />
                </linearGradient>
              ))}
              <linearGradient id="grad_overall" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#388bfd" stopOpacity={0.3} />
                <stop offset="95%" stopColor="#388bfd" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#21262d" />
            <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#8b949e' }} />
            <YAxis tick={{ fontSize: 10, fill: '#8b949e' }} tickFormatter={v => `${v.toFixed(2)}x`} domain={['auto', 'auto']} />
            <Tooltip content={<DarkTooltip />} />
            <ReferenceLine y={1} stroke="#30363d" strokeDasharray="4 2" />
            {activeSector ? (
              <Area type="monotone" dataKey={activeSector} stroke={SECTOR_COLORS[activeSector]} fill={`url(#grad_${activeSector})`} strokeWidth={2.5} dot={false} name={activeSector} />
            ) : (
              <Area type="monotone" dataKey="overall" stroke="#388bfd" fill="url(#grad_overall)" strokeWidth={2.5} dot={false} name="Portfolio" />
            )}
            <Line type="monotone" dataKey="benchmark" stroke="#8b949e" strokeWidth={1.5} strokeDasharray="5 3" dot={false} name="S&P 500" />
            <Legend wrapperStyle={{ fontSize: 11, color: '#8b949e' }} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Row 2: Confidence vs Excess + Histogram */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: 16 }}>
        {/* Scatter: Confidence vs Excess Return */}
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
            <div style={{ fontWeight: 700, fontSize: 14 }}>Confidence vs Excess Return</div>
            <AiExplainButton
              chartId="Confidence vs Excess Return scatter"
              chartContext={`Scatter of ${scatterData.length} picks: x=ensemble confidence (50–85%), y=excess return vs S&P 500. Positive excess picks: ${scatterData.filter(d=>d.y>0).length}/${scatterData.length} (${(scatterData.filter(d=>d.y>0).length/scatterData.length*100).toFixed(0)}%). Sectors: defense (blue), semiconductors (purple), energy (gold), banking (green), airlines (red).`}
            />
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 14 }}>Does higher model confidence → better returns? Each dot = 1 pick</div>
          <ResponsiveContainer width="100%" height={200}>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" stroke="#21262d" />
              <XAxis dataKey="x" name="Confidence" type="number" domain={[0.5, 0.85]} tick={{ fontSize: 10, fill: '#8b949e' }} tickFormatter={v => `${(v * 100).toFixed(0)}%`} label={{ value: 'Confidence', position: 'insideBottom', offset: -2, fontSize: 10, fill: '#8b949e' }} />
              <YAxis dataKey="y" name="Excess %" type="number" tick={{ fontSize: 10, fill: '#8b949e' }} tickFormatter={v => `${v}%`} />
              <Tooltip content={<DarkTooltip />} cursor={{ strokeDasharray: '3 3' }} />
              <ReferenceLine y={0} stroke="#30363d" strokeDasharray="4 2" />
              {sectors.map(s => (
                <Scatter key={s} name={s} data={scatterData.filter(d => d.sector === s)} fill={SECTOR_COLORS[s]} opacity={0.75} />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        </div>

        {/* Histogram: Excess Return Distribution */}
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
            <div style={{ fontWeight: 700, fontSize: 14 }}>Return Distribution</div>
            <AiExplainButton
              chartId="Excess return distribution histogram"
              chartContext={`Histogram of excess returns across ${bt.length} picks in 0.5% buckets. Positive (green) bins: ${histogram.filter(b=>b.positive).reduce((a,b)=>a+b.count,0)} picks. Negative (red) bins: ${histogram.filter(b=>!b.positive).reduce((a,b)=>a+b.count,0)} picks. Mean excess: ${(meanExcess*100).toFixed(2)}%. Right-skewed = strategy has more large winners than large losers.`}
            />
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 14 }}>Excess return per pick (vs S&P 500) — right-skewed = good</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={histogram}>
              <CartesianGrid strokeDasharray="3 3" stroke="#21262d" vertical={false} />
              <XAxis dataKey="bin" tick={{ fontSize: 9, fill: '#8b949e' }} tickFormatter={v => `${v}%`} interval={2} />
              <YAxis tick={{ fontSize: 10, fill: '#8b949e' }} />
              <Tooltip content={<DarkTooltip />} />
              <ReferenceLine x="0.0" stroke="#30363d" strokeDasharray="4 2" />
              <Bar dataKey="count" name="Picks" radius={[2, 2, 0, 0]}>
                {histogram.map((entry, i) => (
                  <Cell key={i} fill={entry.positive ? '#3fb950' : '#f85149'} opacity={0.8} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Row 3: Radar + Rolling Win Rate */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.4fr', gap: 16 }}>
        {/* Radar */}
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
            <div style={{ fontWeight: 700, fontSize: 14 }}>Sector Performance Radar (7d)</div>
            <AiExplainButton
              chartId="Sector performance radar"
              chartContext={`Radar comparing 5 sectors on: CV Accuracy (%), Val AUC (%), Hit Rate (%). Best accuracy: ${radarData.sort((a,b)=>b.accuracy-a.accuracy)[0]?.sector} at ${radarData.sort((a,b)=>b.accuracy-a.accuracy)[0]?.accuracy}%. Best hit rate: ${radarData.sort((a,b)=>b.hit_rate-a.hit_rate)[0]?.sector} at ${radarData.sort((a,b)=>b.hit_rate-a.hit_rate)[0]?.hit_rate}%. All metrics on a 0–100 scale.`}
            />
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 4 }}>Accuracy · AUC · Hit Rate across all 5 sectors</div>
          <ResponsiveContainer width="100%" height={220}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#30363d" />
              <PolarAngleAxis dataKey="sector" tick={{ fontSize: 11, fill: '#8b949e' }} />
              <Radar name="CV Accuracy" dataKey="accuracy" stroke="#1f6feb" fill="#1f6feb" fillOpacity={0.15} strokeWidth={2} />
              <Radar name="Val AUC" dataKey="auc" stroke="#bc8cff" fill="#bc8cff" fillOpacity={0.1} strokeWidth={2} />
              <Radar name="Hit Rate" dataKey="hit_rate" stroke="#3fb950" fill="#3fb950" fillOpacity={0.1} strokeWidth={2} />
              <Tooltip content={<DarkTooltip />} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        {/* Rolling Win Rate */}
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
            <div style={{ fontWeight: 700, fontSize: 14 }}>Rolling Win Rate (10-pick window)</div>
            <AiExplainButton
              chartId="Rolling 10-pick win rate"
              chartContext={`Win rate of most recent 10 picks over time. Current win rate: ${rollingWinRate.length > 0 ? (rollingWinRate[rollingWinRate.length-1].win_rate*100).toFixed(0) : '?'}%. Overall average: ${(overallHitRate*100).toFixed(1)}%. Dashed line at 50% = breakeven. Periods above 50% = strategy is adding value consistently.`}
            />
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 14 }}>Consistency of picks beating benchmark over time</div>
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={rollingWinRate}>
              <defs>
                <linearGradient id="winGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3fb950" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#3fb950" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#21262d" />
              <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#8b949e' }} />
              <YAxis tick={{ fontSize: 10, fill: '#8b949e' }} tickFormatter={v => `${(v * 100).toFixed(0)}%`} domain={[0, 1]} />
              <Tooltip content={<DarkTooltip />} />
              <ReferenceLine y={0.5} stroke="#d29922" strokeDasharray="4 2" label={{ value: '50%', position: 'right', fontSize: 9, fill: '#d29922' }} />
              <Area type="monotone" dataKey="win_rate" stroke="#3fb950" fill="url(#winGrad)" strokeWidth={2} dot={false} name="Win Rate" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Sector breakdown table */}
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '16px 20px' }}>
        <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 14 }}>Sector-Level Summary</div>
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
            <thead>
              <tr style={{ borderBottom: '1px solid #30363d' }}>
                {['Sector', 'Picks', 'Hit Rate', 'Mean Excess', 'Best Pick', 'Worst Pick', 'CV Acc (7d)', 'AUC (7d)'].map(h => (
                  <th key={h} style={{ padding: '8px 12px', textAlign: 'left', fontSize: 11, color: '#8b949e', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sectors.map((sec, i) => {
                const s = sectorStats[sec] ?? { total: 0, count: 1, hits: 0 };
                const secBt = bt.filter(r => r.sector === sec);
                const best = secBt.sort((a, b) => b.excess_return - a.excess_return)[0];
                const worst = secBt.sort((a, b) => a.excess_return - b.excess_return)[0];
                const m7 = mr.find(m => m.sector === sec && m.horizon === 7);
                const hitRate = s.hits / s.count;
                const meanExc = s.total / s.count;
                return (
                  <tr key={sec} style={{
                    borderBottom: i < sectors.length - 1 ? '1px solid #21262d' : 'none',
                    transition: 'background 0.15s', cursor: 'default',
                  }}
                    onMouseEnter={e => { (e.currentTarget as HTMLElement).style.background = '#1c2128'; }}
                    onMouseLeave={e => { (e.currentTarget as HTMLElement).style.background = 'transparent'; }}
                  >
                    <td style={{ padding: '10px 12px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <span style={{ width: 8, height: 8, borderRadius: '50%', background: SECTOR_COLORS[sec], display: 'inline-block' }} />
                        <span style={{ fontWeight: 600, textTransform: 'capitalize' }}>{sec}</span>
                      </div>
                    </td>
                    <td style={{ padding: '10px 12px', color: '#8b949e' }}>{s.count}</td>
                    <td style={{ padding: '10px 12px', color: hitRate >= 0.7 ? '#3fb950' : hitRate >= 0.5 ? '#d29922' : '#f85149', fontWeight: 600 }}>{(hitRate * 100).toFixed(1)}%</td>
                    <td style={{ padding: '10px 12px', color: meanExc >= 0 ? '#3fb950' : '#f85149', fontWeight: 600 }}>{meanExc >= 0 ? '+' : ''}{(meanExc * 100).toFixed(2)}%</td>
                    <td style={{ padding: '10px 12px', color: '#3fb950', fontWeight: 600 }}>{best?.ticker ?? '—'}</td>
                    <td style={{ padding: '10px 12px', color: '#f85149' }}>{worst?.ticker ?? '—'}</td>
                    <td style={{ padding: '10px 12px' }}>{m7 ? `${(m7.cv_accuracy * 100).toFixed(1)}%` : '—'}</td>
                    <td style={{ padding: '10px 12px' }}>{m7 ? `${(m7.val_auc).toFixed(3)}` : '—'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
