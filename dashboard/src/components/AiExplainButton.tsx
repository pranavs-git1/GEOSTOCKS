'use client';

import { useState, useRef } from 'react';

interface AiExplainButtonProps {
  /** Short label for this chart — shown as the question sent to the LLM */
  chartId: string;
  /** Rich context string: actual numbers, trend direction, key stats from the chart */
  chartContext: string;
}

export function AiExplainButton({ chartId, chartContext }: AiExplainButtonProps) {
  const [state, setState] = useState<'idle' | 'loading' | 'open'>('idle');
  const [explanation, setExplanation] = useState('');
  // Cache so clicking again doesn't re-call the API
  const cache = useRef('');

  async function handleClick() {
    if (state === 'open') { setState('idle'); return; }
    if (cache.current) { setExplanation(cache.current); setState('open'); return; }

    setState('loading');
    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: `Explain this chart to me in plain English. What does it show, what's the key takeaway, and what should I act on? Be concise — 2-3 sentences max.`,
          context: `Chart: "${chartId}". Live data: ${chartContext}`,
          explain: true,
        }),
      });
      const data = await res.json();
      const text = data.answer ?? 'Unable to generate explanation.';
      cache.current = text;
      setExplanation(text);
      setState('open');
    } catch {
      setExplanation('Unable to generate explanation right now.');
      setState('open');
    }
  }

  return (
    <div style={{ display: 'inline-block' }}>
      <button
        onClick={handleClick}
        disabled={state === 'loading'}
        style={{
          display: 'flex', alignItems: 'center', gap: 5,
          padding: '4px 10px', borderRadius: 20,
          border: '1px solid rgba(188,140,255,0.35)',
          background: state === 'open'
            ? 'rgba(188,140,255,0.18)'
            : state === 'loading'
            ? 'rgba(188,140,255,0.08)'
            : 'rgba(188,140,255,0.06)',
          color: '#bc8cff',
          fontSize: 11, fontWeight: 600, cursor: state === 'loading' ? 'wait' : 'pointer',
          transition: 'all 0.15s', whiteSpace: 'nowrap',
        }}
        onMouseEnter={e => {
          if (state !== 'loading') (e.currentTarget as HTMLElement).style.background = 'rgba(188,140,255,0.15)';
        }}
        onMouseLeave={e => {
          if (state !== 'loading' && state !== 'open') (e.currentTarget as HTMLElement).style.background = 'rgba(188,140,255,0.06)';
        }}
      >
        {state === 'loading' ? (
          <>
            <span style={{ display: 'inline-block', width: 10, height: 10, border: '1.5px solid #bc8cff', borderTopColor: 'transparent', borderRadius: '50%', animation: 'spin 0.7s linear infinite' }} />
            Thinking...
          </>
        ) : state === 'open' ? (
          <><span>✨</span> Hide</>
        ) : (
          <><span>✨</span> AI Explains</>
        )}
      </button>

      {state === 'open' && (
        <div style={{
          marginTop: 10,
          padding: '12px 14px',
          background: 'rgba(188,140,255,0.06)',
          border: '1px solid rgba(188,140,255,0.2)',
          borderRadius: 10,
          fontSize: 12.5,
          color: '#c9d1d9',
          lineHeight: 1.65,
          maxWidth: 520,
          animation: 'fadeSlideIn 0.2s ease',
        }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
            <span style={{ fontSize: 15, flexShrink: 0 }}>🤖</span>
            <span>{explanation}</span>
          </div>
        </div>
      )}

      <style>{`
        @keyframes spin {
          to { transform: rotate(360deg); }
        }
        @keyframes fadeSlideIn {
          from { opacity: 0; transform: translateY(-6px); }
          to   { opacity: 1; transform: translateY(0); }
        }
      `}</style>
    </div>
  );
}
