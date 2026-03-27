/**
 * GEOSTOCKS — Live Refresh API
 * POST /api/refresh  → starts pipeline in background, returns job id immediately
 * GET  /api/refresh  → returns current pipeline status (running / done / error)
 *
 * Because the pipeline takes 2–4 min, we fire it as a background child process
 * and write a status JSON to public/refresh_status.json.
 * The dashboard polls GET /api/refresh every 5s until done.
 */

import { NextResponse } from 'next/server';
import { spawn } from 'child_process';
import { writeFileSync, readFileSync, existsSync } from 'fs';
import path from 'path';

const PROJECT_ROOT  = path.resolve(process.cwd(), '..');
const PYTHON        = path.join(PROJECT_ROOT, 'venv', 'bin', 'python');
const PIPELINE      = path.join(PROJECT_ROOT, 'pipelines', 'live_pipeline.py');
const STATUS_FILE   = path.join(process.cwd(), 'public', 'refresh_status.json');

type Status = {
  state: 'idle' | 'running' | 'done' | 'error';
  started_at?: string;
  finished_at?: string;
  duration_s?: number;
  picks_count?: number;
  sectors?: string[];
  error?: string;
  logs?: string[];
};

function readStatus(): Status {
  try {
    if (existsSync(STATUS_FILE)) {
      return JSON.parse(readFileSync(STATUS_FILE, 'utf-8')) as Status;
    }
  } catch { /* ignore */ }
  return { state: 'idle' };
}

function writeStatus(s: Status) {
  try { writeFileSync(STATUS_FILE, JSON.stringify(s, null, 2)); } catch { /* ignore */ }
}

// ── GET — poll status ─────────────────────────────────────────────────────────
export async function GET() {
  return NextResponse.json(readStatus());
}

// ── POST — start pipeline ─────────────────────────────────────────────────────
export async function POST(req: Request) {
  const { skipGdelt = true } = await req.json().catch(() => ({}));

  const current = readStatus();
  if (current.state === 'running') {
    return NextResponse.json({ message: 'Pipeline already running', status: current });
  }

  const startedAt = new Date().toISOString();
  const startMs   = Date.now();

  writeStatus({ state: 'running', started_at: startedAt, logs: [] });

  const args = [PIPELINE, '--days', '14'];
  if (skipGdelt) args.push('--skip-gdelt');

  const proc = spawn(PYTHON, args, {
    cwd: PROJECT_ROOT,
    env: { ...process.env },
    detached: false,
  });

  const logs: string[] = [];

  proc.stdout.on('data', (chunk: Buffer) => {
    const lines = chunk.toString().split('\n').filter(Boolean);
    logs.push(...lines);
    // Update status with latest logs while running
    writeStatus({ state: 'running', started_at: startedAt, logs: logs.slice(-30) });
  });

  proc.stderr.on('data', (chunk: Buffer) => {
    const lines = chunk.toString().split('\n').filter(Boolean);
    logs.push(...lines.map((l: string) => `[err] ${l}`));
  });

  proc.on('close', (code) => {
    const duration = (Date.now() - startMs) / 1000;
    const finishedAt = new Date().toISOString();

    if (code !== 0) {
      writeStatus({
        state: 'error',
        started_at: startedAt,
        finished_at: finishedAt,
        duration_s: duration,
        error: `Pipeline exited with code ${code}`,
        logs: logs.slice(-40),
      });
      return;
    }

    // Read fresh picks from dashboard_data.json
    try {
      const raw  = readFileSync(
        path.join(PROJECT_ROOT, 'dashboard', 'public', 'dashboard_data.json'),
        'utf-8',
      );
      const data  = JSON.parse(raw);
      const picks = data.latest_picks ?? [];
      const sectors: string[] = [...new Set<string>(picks.map((p: { sector: string }) => p.sector))];
      writeStatus({
        state: 'done',
        started_at: startedAt,
        finished_at: finishedAt,
        duration_s: Math.round(duration),
        picks_count: picks.length,
        sectors,
        logs: logs.slice(-40),
      });
    } catch {
      writeStatus({
        state: 'done',
        started_at: startedAt,
        finished_at: finishedAt,
        duration_s: Math.round(duration),
        picks_count: 0,
        sectors: [],
        logs: logs.slice(-40),
      });
    }
  });

  proc.on('error', (err) => {
    writeStatus({
      state: 'error',
      started_at: startedAt,
      finished_at: new Date().toISOString(),
      error: err.message,
      logs,
    });
  });

  // Return immediately — client polls GET /api/refresh
  return NextResponse.json({
    message: 'Pipeline started',
    started_at: startedAt,
  });
}
