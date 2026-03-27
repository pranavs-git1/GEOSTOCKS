"""
GEOSTOCKS — LLM Utilities (OpenRouter via openai SDK)

All GenAI touch-points live here. Four fixed, linear calls — no agent framework needed.

WHY NOT LANGGRAPH:
    LangGraph is for multi-step autonomous agents with loops and tool-calling.
    We have 4 deterministic, single-turn prompts. LangGraph would add 300+ MB of
    dependencies and break free Vercel deployment (serverless, no persistent process).
    The openai SDK + OpenRouter is the right tool: lightweight, Vercel-compatible,
    and the official SDK handles retries, timeouts, and typed responses natively.

DEPLOYMENT STRATEGY — zero LLM calls at runtime:
    All outputs (briefing + 5 sector explanations + risk) are pre-computed once per
    day in a batch script and saved as static JSON in data/final/briefings/.
    The Next.js dashboard reads static JSON on page load → zero API calls, zero latency.
    Only answer_query() hits the API live, and only when the user types something.

CALL BUDGET:
    Guaranteed/day  : 6  (1 briefing+risk combined, 5 sector SHAP explanations)
    On-demand       : 1 per user query (only when user types in dashboard)
    Model           : gpt-4o-mini for all calls (~$0.00015 / 1K input tokens)
    Estimated cost  : < $0.01 / day

Usage:
    from utils.llm_utils import (
        generate_daily_briefing,   # feature dict  → markdown brief + risk level
        explain_prediction,        # SHAP top-5    → plain-English "why"
        answer_query,              # free question → analyst reply
        batch_generate_briefings,  # list of days  → static JSON export
    )
"""

from __future__ import annotations

import os
import json
import textwrap
from typing import Any

from openai import OpenAI, AsyncOpenAI
from loguru import logger

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# OpenRouter is fully OpenAI-API-compatible — only base_url changes.
# The openai SDK handles retries, timeouts, and typed responses natively.
_BASE_URL = "https://openrouter.ai/api/v1"
_REFERER  = "https://github.com/vedansh-kapoor/geostocks"

# Single model for all calls — gpt-4o-mini is cheap (~$0.15/1M input tokens)
# and accurate enough for structured briefings and short explanations.
MODEL = "openai/gpt-4o-mini"

_DEFAULT_HEADERS = {"HTTP-Referer": _REFERER}


def _client() -> OpenAI:
    """Synchronous client (batch scripts, notebooks)."""
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key:
        raise EnvironmentError("OPENROUTER_API_KEY not set. Add it to .env")
    return OpenAI(api_key=key, base_url=_BASE_URL, default_headers=_DEFAULT_HEADERS)


def _async_client() -> AsyncOpenAI:
    """Async client (Next.js API routes via python-shell or FastAPI on Railway)."""
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key:
        raise EnvironmentError("OPENROUTER_API_KEY not set. Add it to .env")
    return AsyncOpenAI(api_key=key, base_url=_BASE_URL, default_headers=_DEFAULT_HEADERS)


def _chat(system: str, user: str) -> str:
    """Single synchronous chat turn. Returns assistant content string."""
    resp = _client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    text = resp.choices[0].message.content or ""
    logger.debug("LLM OK — {} input tokens, {} output tokens", resp.usage.prompt_tokens, resp.usage.completion_tokens)
    return text


async def _chat_async(system: str, user: str) -> str:
    """Single async chat turn for dashboard API routes."""
    resp = await _async_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    text = resp.choices[0].message.content or ""
    logger.debug("LLM async OK — {} tokens", resp.usage.total_tokens)
    return text


# ---------------------------------------------------------------------------
# 1. Daily Geopolitical Briefing
# ---------------------------------------------------------------------------

_BRIEFING_SYSTEM = textwrap.dedent("""\
    You are a senior geopolitical-financial analyst producing daily market intelligence.
    Be concise, structured, and data-driven. Never use filler phrases like
    "Certainly!" or "Great question!". Write in terse analyst prose.
""")


def _briefing_prompt(features: dict[str, Any]) -> str:
    return textwrap.dedent(f"""\
        Date: {features.get('date', 'today')}

        Today's geopolitical-macro snapshot:
        - Military events:    {features.get('military_events_count', 'N/A')}
        - Sanctions events:   {features.get('sanctions_events_count', 'N/A')}
        - Protest events:     {features.get('protest_events_count', 'N/A')}
        - Avg Goldstein:      {features.get('avg_goldstein', 'N/A')}  (range −10 to +10, negative = conflict)
        - Avg news tone:      {features.get('avg_tone', 'N/A')}
        - News sentiment:     {features.get('avg_sentiment', 'N/A')}
        - VIX:                {features.get('vix', 'N/A')}
        - Oil (WTI):          ${features.get('oil_price', 'N/A')}
        - 10Y Treasury:       {features.get('treasury_yield_10y', 'N/A')}%
        - Top active regions: {features.get('top_regions', 'N/A')}

        Write a structured briefing with exactly these three sections:

        ## Executive Summary
        2–3 sentences. What is the geopolitical environment today?

        ## Sector Impact
        For each of the 5 sectors (Energy, Defense, Airlines, Semiconductors, Banking),
        one bullet: direction (▲/▼/→) and the primary geopolitical driver.

        ## Risk Level
        One line: **Risk Level: Low / Moderate / Elevated / High** — and one sentence why.
    """)


def generate_daily_briefing(features: dict[str, Any]) -> str:
    """
    Generate a daily geopolitical briefing from today's feature snapshot.

    Returns markdown with three sections: Executive Summary, Sector Impact, Risk Level.
    Risk level is embedded in the briefing — no separate API call needed.

    Args:
        features: Dict with keys: date, military_events_count, sanctions_events_count,
                  protest_events_count, avg_goldstein, avg_tone, avg_sentiment,
                  vix, oil_price, treasury_yield_10y, top_regions.

    Example:
        >>> briefing = generate_daily_briefing({
        ...     "date": "2026-03-14",
        ...     "military_events_count": 47,
        ...     "vix": 22.1,
        ...     "oil_price": 71.40,
        ...     "avg_sentiment": -0.18,
        ... })
    """
    return _chat(_BRIEFING_SYSTEM, _briefing_prompt(features))


async def generate_daily_briefing_async(features: dict[str, Any]) -> str:
    """Async version for dashboard API routes on Railway/Render backend."""
    return await _chat_async(_BRIEFING_SYSTEM, _briefing_prompt(features))


# ---------------------------------------------------------------------------
# 2. Prediction Explanation (SHAP → natural language)
# ---------------------------------------------------------------------------

def explain_prediction(
    sector: str,
    direction: str,
    confidence: float,
    shap_top: list[dict[str, Any]],
) -> str:
    """
    Convert SHAP top-5 feature values into a plain-English prediction explanation.

    Args:
        sector:     e.g. "defense"
        direction:  "UP" or "DOWN"
        confidence: model confidence 0–1, e.g. 0.73
        shap_top:   List of dicts with keys: feature, value, shap_value, description.

    Returns:
        2–3 sentence explanation suitable for display on the dashboard.

    Example:
        >>> explain_prediction("defense", "UP", 0.74, [
        ...     {"feature": "military_events_count_7d_sum", "value": 47,
        ...      "shap_value": 0.31, "description": "7-day military event count"},
        ... ])
    """
    shap_lines = "\n".join(
        f"  - {s['description']} = {s['value']} "
        f"(SHAP: {'+' if s['shap_value'] >= 0 else ''}{s['shap_value']:.3f})"
        for s in shap_top[:5]
    )
    user_msg = textwrap.dedent(f"""\
        Model prediction: {sector.upper()} sector → {direction} (confidence {confidence:.0%})

        Top SHAP features:
        {shap_lines}

        Write 2–3 sentences in plain English explaining WHY the model predicts this.
        Mention the specific features. Be direct. No filler.
    """)
    return _chat(
        "You explain ML model predictions to non-technical investors. Be clear and concise.",
        user_msg,
    )


# ---------------------------------------------------------------------------
# 3. Risk Level — extracted from briefing, not a separate call
# ---------------------------------------------------------------------------

_RISK_LEVELS = ("Low", "Moderate", "Elevated", "High")


def extract_risk_from_briefing(briefing_text: str) -> dict[str, str]:
    """
    Parse the Risk Level line out of a briefing generated by generate_daily_briefing().
    No extra API call — the risk is already embedded in the briefing.

    Returns:
        {"level": "Elevated", "reason": "...one sentence..."}
    """
    for line in briefing_text.splitlines():
        if "Risk Level:" in line:
            for level in _RISK_LEVELS:
                if level in line:
                    # Try to grab the reason after the em-dash
                    parts = line.split("—", 1)
                    reason = parts[1].strip() if len(parts) > 1 else ""
                    return {"level": level, "reason": reason}
    return {"level": "Moderate", "reason": "Could not parse risk from briefing."}


# ---------------------------------------------------------------------------
# 4. Natural Language Dashboard Query
# ---------------------------------------------------------------------------

_QUERY_SYSTEM = textwrap.dedent("""\
    You are a geopolitical-financial analyst with access to a market intelligence system
    covering 5 sectors (Energy, Defense, Airlines, Semiconductors, Banking) and 52 stocks
    over 15 months (Jan 2025 – Mar 2026). The system uses GDELT events, Guardian news,
    FRED macro data, and ML models. Answer questions concisely and factually.
    If you don't know something from the provided context, say so clearly.
""")


def answer_query(question: str, context: dict[str, Any] | None = None) -> str:
    """
    Answer a natural language question about the current market/geopolitical picture.
    Used in the dashboard "Ask anything" box — called live on user input only.

    Args:
        question: User's free-text question.
        context:  Optional dict of current data snapshot to ground the answer.

    Returns:
        Markdown-formatted answer string.

    Example:
        >>> answer_query(
        ...     "Why did defense stocks spike this week?",
        ...     context={"military_events_count_7d_sum": 89, "vix": 24.3},
        ... )
    """
    context_str = ""
    if context:
        context_str = "\n\nCurrent data context:\n" + "\n".join(
            f"  {k}: {v}" for k, v in context.items()
        )
    return _chat(_QUERY_SYSTEM, question + context_str)


async def answer_query_async(
    question: str, context: dict[str, Any] | None = None
) -> str:
    """Async version for streaming dashboard responses."""
    context_str = ""
    if context:
        context_str = "\n\nCurrent data context:\n" + "\n".join(
            f"  {k}: {v}" for k, v in context.items()
        )
    return await _chat_async(_QUERY_SYSTEM, question + context_str)


# ---------------------------------------------------------------------------
# Batch export — pre-compute everything once per day → static JSON
# ---------------------------------------------------------------------------

def batch_generate_briefings(
    daily_features: list[dict[str, Any]],
    output_path: str | None = None,
) -> list[dict[str, str]]:
    """
    Pre-generate briefings + risk levels for a list of days.
    Saves to static JSON consumed by the Next.js dashboard at build time.
    Zero LLM calls on page load — dashboard reads this file directly.

    Args:
        daily_features: List of feature dicts, one per day (from aggregated.parquet).
        output_path:    JSON path to write, e.g. "data/final/briefings/all.json"

    Returns:
        List of dicts: [{"date", "briefing", "risk_level", "risk_reason"}, ...]
    """
    results = []
    for features in daily_features:
        date_str = str(features.get("date", "unknown"))
        logger.info("Generating briefing for {}", date_str)
        try:
            briefing = generate_daily_briefing(features)
            risk = extract_risk_from_briefing(briefing)
            results.append({
                "date": date_str,
                "briefing": briefing,
                "risk_level": risk["level"],
                "risk_reason": risk["reason"],
            })
        except Exception as e:
            logger.error("Failed briefing for {}: {}", date_str, e)
            results.append({
                "date": date_str,
                "briefing": "Briefing unavailable.",
                "risk_level": "Unknown",
                "risk_reason": str(e),
            })

    if output_path:
        import pathlib
        pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved {} briefings → {}", len(results), output_path)

    return results

