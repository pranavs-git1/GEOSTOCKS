import { NextResponse } from 'next/server';
import { readFileSync, existsSync } from 'fs';
import { join } from 'path';

const PORTFOLIO_PATH = join(process.cwd(), '..', 'data', 'final', 'portfolio.json');
const PUBLIC_PATH    = join(process.cwd(), 'public', 'portfolio.json');

export async function GET() {
  // Try data/final first, then public fallback
  const filePath = existsSync(PORTFOLIO_PATH) ? PORTFOLIO_PATH
                 : existsSync(PUBLIC_PATH)    ? PUBLIC_PATH
                 : null;

  if (!filePath) {
    return NextResponse.json(
      {
        generated_at: new Date().toISOString(),
        account: null,
        open_positions: [],
        closed_trades: [],
        summary: {},
        _note: 'portfolio.json not found — run paper_trader.py first',
      },
      { status: 200 },
    );
  }

  try {
    const raw = readFileSync(filePath, 'utf-8');
    const data = JSON.parse(raw);
    return NextResponse.json(data);
  } catch (e) {
    return NextResponse.json({ error: String(e) }, { status: 500 });
  }
}
