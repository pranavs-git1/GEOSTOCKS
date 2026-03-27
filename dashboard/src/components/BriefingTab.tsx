'use client';

import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { DashboardData } from '@/lib/types';
import { AiExplainButton } from './AiExplainButton';

const RISK_COLOR: Record<string, string> = {
  High: 'var(--red)', Elevated: 'var(--yellow)', Moderate: 'var(--cyan)', Low: 'var(--green)',
};
const RISK_BG: Record<string, string> = {
  High: 'rgba(248,81,73,0.08)', Elevated: 'rgba(210,153,34,0.08)', Moderate: 'rgba(57,211,83,0.08)', Low: 'rgba(63,185,80,0.08)',
};

export function BriefingTab({ data }: { data: DashboardData }) {
  const sorted = [...data.briefings].sort((a, b) => b.date.localeCompare(a.date));
  const [selected, setSelected] = useState(sorted[0]?.date ?? '');

  const current = sorted.find(b => b.date === selected) ?? sorted[0];

  return (
    <div style={{ display: 'flex', gap: 16, height: '100%' }}>
      {/* Date sidebar */}
      <div style={{
        width: 160, flexShrink: 0, display: 'flex', flexDirection: 'column', gap: 4,
        overflowY: 'auto',
      }}>
        <div style={{ fontSize: 11, color: 'var(--muted)', padding: '0 4px 8px', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
          Briefings
        </div>
        {sorted.map(b => (
          <button key={b.date} onClick={() => setSelected(b.date)} style={{
            padding: '8px 10px', borderRadius: 8, border: 'none', cursor: 'pointer',
            textAlign: 'left', transition: 'all 0.15s',
            background: selected === b.date ? 'var(--surface-2)' : 'transparent',
            borderLeft: selected === b.date ? `3px solid ${RISK_COLOR[b.risk_level] ?? 'var(--accent)'}` : '3px solid transparent',
          }}>
            <div style={{ fontSize: 12, fontWeight: selected === b.date ? 600 : 400, color: selected === b.date ? 'var(--foreground)' : 'var(--muted)' }}>
              {b.date}
            </div>
            <div style={{ fontSize: 10, color: RISK_COLOR[b.risk_level] ?? 'var(--muted)', marginTop: 2 }}>
              {b.risk_level}
            </div>
          </button>
        ))}
      </div>

      {/* Main briefing */}
      {current && (
        <div style={{ flex: 1, overflowY: 'auto', minWidth: 0 }}>
          <div style={{
            padding: '14px 18px', borderRadius: 10, marginBottom: 16,
            background: RISK_BG[current.risk_level] ?? 'var(--surface)',
            border: `1px solid ${RISK_COLOR[current.risk_level] ?? 'var(--border)'}`,
            display: 'flex', alignItems: 'center', gap: 12,
          }}>
            <div style={{ fontSize: 24 }}>{current.risk_level === 'High' ? '🔴' : '🟡'}</div>
            <div>
              <div style={{ fontWeight: 700, fontSize: 15 }}>
                Risk Level: <span style={{ color: RISK_COLOR[current.risk_level] }}>{current.risk_level}</span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 3 }}>{current.risk_reason}</div>
            </div>
            <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 12, flexShrink: 0 }}>
              <AiExplainButton
                chartId="Geopolitical risk summary"
                chartContext={`Briefing date: ${current.date}. Risk level: ${current.risk_level}. Risk reason: "${current.risk_reason}". This is an LLM-generated daily geopolitical risk assessment based on GDELT events, Guardian news sentiment, VIX, and oil prices.`}
              />
              <div style={{ fontSize: 12, color: 'var(--muted)' }}>{current.date}</div>
            </div>
          </div>

          <div style={{
            padding: '20px 24px', background: 'var(--surface)', borderRadius: 10,
            border: '1px solid var(--border)',
            fontSize: 13.5, lineHeight: 1.7, color: 'var(--foreground)',
          }}>
            <div className="prose-chat">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{current.briefing}</ReactMarkdown>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
