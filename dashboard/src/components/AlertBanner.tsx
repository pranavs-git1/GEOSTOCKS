'use client';

import { useState, useEffect } from 'react';

interface Alert {
  id: string;
  type: string;
  severity: 'danger' | 'warning' | 'success' | 'info';
  icon: string;
  title: string;
  message: string;
  created_at: string;
  dismissed?: boolean;
  confidence?: number;
  vix_level?: number;
  vix_change_pct?: number;
  z_score?: number;
  sector?: string;
  ticker?: string;
}

const SEVERITY_STYLES: Record<string, { bg: string; border: string; color: string }> = {
  danger:  { bg: 'rgba(218,54,51,0.10)',  border: 'rgba(218,54,51,0.35)',  color: '#f85149' },
  warning: { bg: 'rgba(210,153,34,0.10)', border: 'rgba(210,153,34,0.35)', color: '#d29922' },
  success: { bg: 'rgba(35,134,54,0.10)',  border: 'rgba(35,134,54,0.35)',  color: '#3fb950' },
  info:    { bg: 'rgba(31,111,235,0.10)', border: 'rgba(31,111,235,0.35)', color: '#388bfd' },
};

export function AlertBanner() {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [dismissed, setDismissed] = useState<Set<string>>(new Set());

  useEffect(() => {
    // Load from localStorage: previously dismissed ids
    try {
      const stored = localStorage.getItem('geostocks_dismissed_alerts');
      if (stored) setDismissed(new Set(JSON.parse(stored)));
    } catch { /* noop */ }

    // Fetch alerts.json
    fetch('/alerts.json?t=' + Date.now())
      .then(r => r.ok ? r.json() : [])
      .then((data: Alert[]) => setAlerts(data))
      .catch(() => { /* no alerts file yet — silent */ });
  }, []);

  const dismiss = (id: string) => {
    const next = new Set([...dismissed, id]);
    setDismissed(next);
    try { localStorage.setItem('geostocks_dismissed_alerts', JSON.stringify([...next])); } catch { /* noop */ }
  };

  const visible = alerts.filter(a => !dismissed.has(a.id));
  if (visible.length === 0) return null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, padding: '8px 20px 0', flexShrink: 0 }}>
      {visible.map(alert => {
        const s = SEVERITY_STYLES[alert.severity] ?? SEVERITY_STYLES.info;
        return (
          <div key={alert.id} style={{
            display: 'flex', alignItems: 'center', gap: 10,
            padding: '8px 14px', borderRadius: 8,
            background: s.bg, border: `1px solid ${s.border}`,
            animation: 'fadeSlideIn 0.3s ease',
          }}>
            <span style={{ fontSize: 16, flexShrink: 0 }}>{alert.icon}</span>
            <div style={{ flex: 1, minWidth: 0 }}>
              <span style={{ fontWeight: 700, fontSize: 12, color: s.color, marginRight: 6 }}>
                {alert.title}
              </span>
              <span style={{ fontSize: 11, color: '#8b949e' }}>{alert.message}</span>
            </div>
            <span style={{ fontSize: 10, color: '#8b949e', flexShrink: 0, marginLeft: 8 }}>
              {new Date(alert.created_at).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' })}
            </span>
            <button
              onClick={() => dismiss(alert.id)}
              style={{
                background: 'none', border: 'none', color: '#8b949e',
                cursor: 'pointer', fontSize: 14, padding: '0 4px', flexShrink: 0,
              }}
              title="Dismiss"
            >
              ✕
            </button>
          </div>
        );
      })}
    </div>
  );
}
