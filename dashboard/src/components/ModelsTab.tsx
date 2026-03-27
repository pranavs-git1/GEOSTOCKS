'use client';

import { useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
  Cell, RadarChart, Radar, PolarGrid, PolarAngleAxis, Legend,
  LineChart, Line, ReferenceLine,
} from 'recharts';
import { DashboardData } from '@/lib/types';
import { AiExplainButton } from './AiExplainButton';

const SECTOR_COLORS: Record<string, string> = {
  defense: '#1f6feb', semiconductors: '#bc8cff',
  energy: '#d29922', banking: '#3fb950', airlines: '#f85149',
};
const SECTOR_ICONS: Record<string, string> = {
  defense: '🛡️', semiconductors: '💻', energy: '⚡', banking: '🏦', airlines: '✈️',
};

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const DarkTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: '#1c2128', border: '1px solid #30363d', padding: '10px 14px', borderRadius: 8, fontSize: 12 }}>
      <div style={{ fontWeight: 700, marginBottom: 6, color: '#e6edf3' }}>{label}</div>
      {payload.map((p: { name: string; value: number; color: string }) => (
        <div key={p.name} style={{ color: p.color, display: 'flex', justifyContent: 'space-between', gap: 16 }}>
          <span>{p.name}</span><span style={{ fontWeight: 600 }}>{p.value}%</span>
        </div>
      ))}
    </div>
  );
};

export function ModelsTab({ data }: { data: DashboardData }) {
  const [horizon, setHorizon] = useState<3 | 7>(7);
  const sectors = ['defense', 'semiconductors', 'energy', 'banking', 'airlines'];

  const filteredMr = data.model_results.filter(m => m.horizon === horizon);

  const accBarData = filteredMr.map(m => ({
    sector: m.sector.slice(0, 4).toUpperCase(),
    accuracy: +(m.cv_accuracy * 100).toFixed(1),
    auc: +(m.val_auc * 100).toFixed(1),
    color: SECTOR_COLORS[m.sector],
  }));

  const radarAll = sectors.map(sec => {
    const m3 = data.model_results.find(m => m.sector === sec && m.horizon === 3);
    const m7 = data.model_results.find(m => m.sector === sec && m.horizon === 7);
    return {
      sector: sec.slice(0, 4).toUpperCase(),
      '3d Acc': +((m3?.cv_accuracy ?? 0) * 100).toFixed(1),
      '7d Acc': +((m7?.cv_accuracy ?? 0) * 100).toFixed(1),
      '3d AUC': +((m3?.val_auc ?? 0) * 100).toFixed(1),
      '7d AUC': +((m7?.val_auc ?? 0) * 100).toFixed(1),
    };
  });

  const excessData = sectors.map(sec => {
    const m = data.model_results.find(r => r.sector === sec && r.horizon === horizon);
    return {
      sector: sec.slice(0, 4).toUpperCase(),
      excess: +((m?.excess_return ?? 0) * 100).toFixed(2),
      hit_rate: +((m?.hit_rate ?? 0) * 100).toFixed(1),
      color: SECTOR_COLORS[sec],
    };
  });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>

      {/* Architecture header */}
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
        <div style={{ fontWeight: 800, fontSize: 16, marginBottom: 4 }}>Ensemble Architecture</div>
        <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 16 }}>10 models total (5 sectors × 2 horizons), each a weighted soft-vote ensemble</div>
        <div style={{ display: 'flex', gap: 0, marginBottom: 20, border: '1px solid #30363d', borderRadius: 10, overflow: 'hidden' }}>
          {[
            { name: 'XGBoost', weight: '40%', color: '#1f6feb', desc: 'Gradient boosted trees, SHAP-selected features' },
            { name: 'LightGBM', weight: '40%', color: '#bc8cff', desc: 'Leaf-wise trees, fast on sparse geopolitical data' },
            { name: 'Logistic', weight: '20%', color: '#3fb950', desc: 'Calibrated anchor — prevents overfit on small data' },
          ].map((m, i) => (
            <div key={m.name} style={{
              flex: 1, padding: '16px 18px',
              borderRight: i < 2 ? '1px solid #30363d' : 'none',
              background: '#0d1117',
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <span style={{ fontWeight: 700, fontSize: 15, color: m.color }}>{m.name}</span>
                <span style={{ fontSize: 20, fontWeight: 800, color: m.color }}>{m.weight}</span>
              </div>
              <div style={{ height: 4, background: '#21262d', borderRadius: 2, overflow: 'hidden', marginBottom: 8 }}>
                <div style={{ width: m.weight, height: '100%', background: m.color, borderRadius: 2 }} />
              </div>
              <div style={{ fontSize: 11, color: '#8b949e' }}>{m.desc}</div>
            </div>
          ))}
        </div>

        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
          {[
            { label: 'Training Rows/Sector', value: '303' },
            { label: 'Features', value: '263' },
            { label: 'Optuna Trials', value: '40' },
            { label: 'Feature Selection', value: 'SHAP top-K' },
            { label: 'Calibration', value: 'Platt scaling' },
            { label: 'Val Period', value: 'Nov–Dec 2025' },
          ].map(item => (
            <div key={item.label} style={{ padding: '8px 14px', background: '#0d1117', border: '1px solid #30363d', borderRadius: 8 }}>
              <div style={{ fontSize: 10, color: '#8b949e' }}>{item.label}</div>
              <div style={{ fontSize: 14, fontWeight: 700 }}>{item.value}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Horizon toggle + charts */}
      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
        <span style={{ fontSize: 12, color: '#8b949e', alignSelf: 'center' }}>Horizon:</span>
        {([3, 7] as const).map(h => (
          <button key={h} onClick={() => setHorizon(h)} style={{
            padding: '5px 14px', borderRadius: 20, border: `1px solid ${horizon === h ? '#1f6feb' : '#30363d'}`,
            background: horizon === h ? 'rgba(31,111,235,0.15)' : 'transparent',
            color: horizon === h ? '#388bfd' : '#8b949e',
            fontSize: 12, fontWeight: 600, cursor: 'pointer', transition: 'all 0.15s',
          }}>{h}d</button>
        ))}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        {/* CV Accuracy + AUC grouped bar */}
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
            <div style={{ fontWeight: 700, fontSize: 14 }}>CV Accuracy vs Validation AUC ({horizon}d)</div>
            <AiExplainButton
              chartId={`CV Accuracy vs AUC ${horizon}d`}
              chartContext={`Grouped bar chart for ${horizon}d horizon. ${accBarData.map(d => `${d.sector}: accuracy ${d.accuracy}%, AUC ${d.auc}%`).join('; ')}. CV accuracy = 5-fold walk-forward. AUC = area under ROC on Nov–Dec 2025 holdout. AUC > 0.7 = strong classifier.`}
            />
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 14 }}>5-fold walk-forward cross-validation · Nov–Dec 2025 val set</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={accBarData} barGap={4}>
              <CartesianGrid strokeDasharray="3 3" stroke="#21262d" />
              <XAxis dataKey="sector" tick={{ fontSize: 11, fill: '#e6edf3', fontWeight: 600 }} />
              <YAxis tick={{ fontSize: 10, fill: '#8b949e' }} domain={[45, 80]} tickFormatter={v => `${v}%`} />
              <Tooltip content={<DarkTooltip />} />
              <Bar dataKey="accuracy" name="CV Accuracy %" radius={[3, 3, 0, 0]} barSize={16}>
                {accBarData.map((entry, i) => <Cell key={i} fill={entry.color} />)}
              </Bar>
              <Bar dataKey="auc" name="Val AUC %" fill="#bc8cff" radius={[3, 3, 0, 0]} barSize={16} opacity={0.8} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Excess return + hit rate */}
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
            <div style={{ fontWeight: 700, fontSize: 14 }}>Ranker Excess Return & Hit Rate ({horizon}d)</div>
            <AiExplainButton
              chartId={`Excess return and hit rate ${horizon}d`}
              chartContext={`Dual-axis bar chart. ${excessData.map(d => `${d.sector}: excess ${d.excess}%, hit rate ${d.hit_rate}%`).join('; ')}. Excess return = mean gain vs S&P 500 per pick. Hit rate = % of picks that beat S&P. A hit rate >60% with positive excess = reliable alpha.`}
            />
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 14 }}>Excess return vs S&P 500 · % of picks beating benchmark</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={excessData} barGap={4}>
              <CartesianGrid strokeDasharray="3 3" stroke="#21262d" />
              <XAxis dataKey="sector" tick={{ fontSize: 11, fill: '#e6edf3', fontWeight: 600 }} />
              <YAxis yAxisId="left" tick={{ fontSize: 10, fill: '#8b949e' }} tickFormatter={v => `${v}%`} />
              <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 10, fill: '#8b949e' }} tickFormatter={v => `${v}%`} domain={[0, 100]} />
              <Tooltip content={<DarkTooltip />} />
              <Bar yAxisId="left" dataKey="excess" name="Mean Excess %" radius={[3, 3, 0, 0]} barSize={16}>
                {excessData.map((entry, i) => <Cell key={i} fill={entry.excess >= 0 ? entry.color : '#f85149'} />)}
              </Bar>
              <Bar yAxisId="right" dataKey="hit_rate" name="Hit Rate %" fill="#8b949e" radius={[3, 3, 0, 0]} barSize={16} opacity={0.5} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 3d vs 7d radar comparison */}
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '20px 24px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
          <div style={{ fontWeight: 700, fontSize: 14 }}>3d vs 7d Horizon Comparison — All Sectors</div>
          <AiExplainButton
            chartId="3d vs 7d horizon radar comparison"
            chartContext={`Two radars comparing all 5 sectors. Left: accuracy (3d=${radarAll.map(r=>r['3d Acc']).join('/')}%, 7d=${radarAll.map(r=>r['7d Acc']).join('/%')}%). Right: AUC (3d vs 7d). Key insight: 7d horizon outperforms 3d for most sectors — geopolitical events need ~1 week to fully price into markets.`}
          />
        </div>
        <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 4 }}>7d consistently outperforms 3d — geopolitical signals need time to materialise in prices</div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 0 }}>
          <ResponsiveContainer width="100%" height={240}>
            <RadarChart data={radarAll}>
              <PolarGrid stroke="#30363d" />
              <PolarAngleAxis dataKey="sector" tick={{ fontSize: 11, fill: '#8b949e' }} />
              <Radar name="3d Accuracy" dataKey="3d Acc" stroke="#d29922" fill="#d29922" fillOpacity={0.12} strokeWidth={2} />
              <Radar name="7d Accuracy" dataKey="7d Acc" stroke="#1f6feb" fill="#1f6feb" fillOpacity={0.12} strokeWidth={2} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Tooltip content={<DarkTooltip />} />
            </RadarChart>
          </ResponsiveContainer>
          <ResponsiveContainer width="100%" height={240}>
            <RadarChart data={radarAll}>
              <PolarGrid stroke="#30363d" />
              <PolarAngleAxis dataKey="sector" tick={{ fontSize: 11, fill: '#8b949e' }} />
              <Radar name="3d AUC" dataKey="3d AUC" stroke="#d29922" fill="#d29922" fillOpacity={0.12} strokeWidth={2} />
              <Radar name="7d AUC" dataKey="7d AUC" stroke="#bc8cff" fill="#bc8cff" fillOpacity={0.12} strokeWidth={2} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Tooltip content={<DarkTooltip />} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Per-sector detailed cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 12 }}>
        {sectors.map(sec => {
          const color = SECTOR_COLORS[sec];
          const m3 = data.model_results.find(m => m.sector === sec && m.horizon === 3);
          const m7 = data.model_results.find(m => m.sector === sec && m.horizon === 7);
          return (
            <div key={sec} style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, overflow: 'hidden', borderTop: `3px solid ${color}`, padding: '14px 14px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 12 }}>
                <span style={{ fontSize: 16 }}>{SECTOR_ICONS[sec]}</span>
                <span style={{ fontWeight: 700, fontSize: 13, textTransform: 'capitalize' }}>{sec}</span>
              </div>
              {[{ h: '3d', m: m3 }, { h: '7d', m: m7 }].map(({ h, m }) => (
                <div key={h} style={{ marginBottom: 12 }}>
                  <div style={{ fontSize: 11, color, fontWeight: 700, marginBottom: 6 }}>{h} Horizon</div>
                  <div style={{ fontSize: 11, color: '#8b949e', marginBottom: 3 }}>CV Accuracy</div>
                  <div style={{ height: 4, background: '#21262d', borderRadius: 2, overflow: 'hidden', marginBottom: 4 }}>
                    <div style={{ width: `${(m?.cv_accuracy ?? 0) * 100}%`, height: '100%', background: color }} />
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
                    <span style={{ color: '#8b949e' }}>Acc</span>
                    <span style={{ fontWeight: 700, color }}>{m ? `${(m.cv_accuracy * 100).toFixed(1)}%` : '—'}</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                    <span style={{ color: '#8b949e' }}>AUC</span>
                    <span style={{ fontWeight: 700 }}>{m ? m.val_auc.toFixed(3) : '—'}</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginTop: 4 }}>
                    <span style={{ color: '#8b949e' }}>Hit Rate</span>
                    <span style={{ fontWeight: 700, color: (m?.hit_rate ?? 0) >= 0.7 ? '#3fb950' : '#d29922' }}>{m ? `${(m.hit_rate * 100).toFixed(0)}%` : '—'}</span>
                  </div>
                </div>
              ))}
            </div>
          );
        })}
      </div>

      {/* Confidence Calibration Chart — Phase F */}
      {data.calibration && data.calibration.length > 0 && (() => {
        const calData = [
          ...data.calibration!.map(b => ({
            bin: b.bin_label,
            predicted: b.predicted_conf,
            actual: b.actual_hit_rate,
            n: b.n_samples,
          })),
        ];
        // Perfect calibration reference line data
        const diagData = [
          { predicted: 50, perfect: 50 },
          { predicted: 100, perfect: 100 },
        ];
        const calContext = data.calibration!.map(b =>
          `${b.bin_label}: predicted ${b.predicted_conf}%, actual ${b.actual_hit_rate}% (n=${b.n_samples})`
        ).join('; ');
        return (
          <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 12, padding: '16px 20px', marginTop: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
              <div style={{ fontWeight: 700, fontSize: 14 }}>Confidence Calibration</div>
              <AiExplainButton chartId="calibration curve" chartContext={`Calibration: ${calContext}. Perfect calibration = predicted% equals actual%. Model is well-calibrated if the line tracks the dashed diagonal.`} />
            </div>
            <div style={{ fontSize: 12, color: '#8b949e', marginBottom: 14 }}>
              When the model says X% confidence, how often is it actually right?
              <span style={{ color: '#3fb950', marginLeft: 8 }}>— Actual hit rate</span>
              <span style={{ color: '#30363d', marginLeft: 8, borderBottom: '2px dashed #8b949e', paddingBottom: 1 }}>– – Perfect calibration</span>
            </div>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={calData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid stroke="#21262d" strokeDasharray="3 3" />
                <XAxis dataKey="predicted" type="number" domain={[50, 100]} tickFormatter={v => `${v}%`} tick={{ fill: '#8b949e', fontSize: 11 }} label={{ value: 'Model Confidence', position: 'insideBottom', offset: -2, fill: '#8b949e', fontSize: 11 }} />
                <YAxis domain={[50, 100]} tickFormatter={v => `${v}%`} tick={{ fill: '#8b949e', fontSize: 11 }} width={42} />
                <Tooltip
                  contentStyle={{ background: '#1c2128', border: '1px solid #30363d', borderRadius: 8, fontSize: 12 }}
                  formatter={(val, name) => [`${val}%`, name === 'actual' ? 'Actual Hit Rate' : String(name)]}
                  labelFormatter={v => `Predicted: ${v}%`}
                />
                <ReferenceLine
                  segment={[{ x: 50, y: 50 }, { x: 100, y: 100 }]}
                  stroke="#30363d" strokeDasharray="6 3" strokeWidth={1.5}
                  label={{ value: 'Perfect', position: 'insideTopLeft', fill: '#8b949e', fontSize: 10 }}
                />
                <Line
                  dataKey="actual" stroke="#3fb950" strokeWidth={2.5}
                  dot={{ r: 5, fill: '#3fb950', strokeWidth: 0 }}
                  activeDot={{ r: 7 }}
                  name="actual"
                />
              </LineChart>
            </ResponsiveContainer>
            <div style={{ display: 'flex', gap: 8, marginTop: 12, flexWrap: 'wrap' }}>
              {data.calibration!.map(b => (
                <div key={b.bin_label} style={{ flex: '1 1 auto', minWidth: 80, padding: '8px 12px', background: '#0d1117', borderRadius: 8, border: '1px solid #21262d', textAlign: 'center' }}>
                  <div style={{ fontSize: 10, color: '#8b949e' }}>{b.bin_label}</div>
                  <div style={{ fontSize: 15, fontWeight: 700, color: b.actual_hit_rate >= b.predicted_conf ? '#3fb950' : '#f85149' }}>
                    {b.actual_hit_rate}%
                  </div>
                  <div style={{ fontSize: 10, color: '#8b949e' }}>n={b.n_samples}</div>
                </div>
              ))}
            </div>
          </div>
        );
      })()}
    </div>
  );
}
