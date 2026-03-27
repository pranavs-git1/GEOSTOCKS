export interface ShapDriver {
  feature: string;
  value: number;
  direction: '↑' | '↓';
  rank: number;
}

export interface Pick {
  date: string;
  sector: string;
  ticker: string;
  composite_score: number;
  ensemble_confidence: number;
  return_3d: number;
  return_7d: number;
  forward_return: number | null;
  benchmark_return: number | null;
  excess_return: number;
  shap_drivers?: ShapDriver[];
}

export interface Briefing {
  date: string;
  briefing: string;
  risk_level: string;
  risk_reason: string;
}

export interface ModelResult {
  sector: string;
  horizon: number;
  cv_accuracy: number;
  val_auc: number;
  excess_return: number;
  hit_rate: number;
}

export interface BacktestRow {
  date: string;
  sector: string;
  ticker: string;
  composite_score: number;
  ensemble_confidence: number;
  return_3d: number;
  return_7d: number;
  forward_return: number;
  benchmark_return: number;
  excess_return: number;
}

export interface SectorScore {
  confidence: number;
  direction: 'UP' | 'DOWN';
  top_tickers: string[];
  avg_excess_return?: number;
}

export interface DashboardData {
  generated_at: string;
  latest_ranking_date: string;
  is_live_prediction?: boolean;
  briefings: Briefing[];
  latest_picks: Pick[];
  all_sector_scores?: Record<string, SectorScore>;
  backtest: BacktestRow[];
  model_results: ModelResult[];
  calibration?: CalibrationBin[];
}

export interface CalibrationBin {
  bin_label: string;
  predicted_conf: number;
  actual_hit_rate: number;
  n_samples: number;
}

export interface OpenPosition {
  ticker: string;
  sector: string;
  qty: number;
  entry_price: number;
  current_price: number;
  market_value: number;
  unrealized_pnl_pct: number;
  unrealized_pnl_usd: number;
  days_held: number;
  days_remaining: number;
}

export interface ClosedTrade {
  ticker: string;
  sector: string;
  open_date: string;
  close_date: string | null;
  entry_price: number | null;
  close_price: number | null;
  qty: number | null;
  pnl_pct: number | null;
  pnl_usd: number | null;
  won: boolean | null;
}

export interface AlpacaAccount {
  portfolio_value: number;
  cash: number;
  equity: number;
  buying_power: number;
  unrealized_pl: number;
  unrealized_plpc: number;
  error?: string;
}

export interface PortfolioSummary {
  total_trades: number;
  win_rate: number;
  avg_pnl_pct: number;
  total_pnl_usd: number;
  best_trade?: ClosedTrade;
  worst_trade?: ClosedTrade;
}

export interface PendingOrder {
  order_id: string;
  ticker: string;
  side: string;
  type: string;
  status: string;
  notional: number | null;
  qty: number | null;
  created_at: string;
}

export interface PortfolioData {
  generated_at: string;
  account: AlpacaAccount | null;
  open_positions: OpenPosition[];
  pending_orders: PendingOrder[];
  closed_trades: ClosedTrade[];
  summary: Partial<PortfolioSummary>;
  _note?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
}
