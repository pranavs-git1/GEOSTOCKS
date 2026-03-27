# GEOSTOCKS

Geopolitical Stock Prediction Model — Predicts sector-level stock movements using geopolitical events, news sentiment, and macroeconomic indicators.

## Overview

GEOSTOCKS uses machine learning to predict stock sector performance based on global events. The system processes GDELT event data, financial news, and market indicators to generate daily predictions and rankings.

## Features

- **Ensemble Models**: XGBoost + LightGBM + Logistic Regression for robust predictions
- **LLM Integration**: OpenRouter-powered explanations and daily briefings
- **Stock Ranker**: Individual stock picks within predicted-up sectors
- **Web Dashboard**: Next.js interface with predictions, backtests, and chatbot
- **Chatbot**: Query insights using web search and LLM

## Architecture

- **Data Pipeline**: GDELT events, news sentiment, market data
- **Models**: Sector-level direction prediction (3d/7d horizons)
- **Dashboard**: Next.js 14 + shadcn/ui + chatbot
- **APIs**: OpenRouter (LLM), Tavily (web search)

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   cd dashboard && npm install
   ```

2. **Set Environment Variables**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Run Pipeline**:
   ```bash
   python -m pipelines.gdelt_pipeline
   python -m pipelines.news_pipeline
   ```

4. **Train Models**:
   ```bash
   python -c "from models.xgb_model import train_all_advanced; train_all_advanced(...)"
   ```

5. **Start Dashboard**:
   ```bash
   cd dashboard && npm run dev
   ```

## Project Structure

```
GEOSTOCKS/
├── config/          # Settings and constants
├── data/            # Processed datasets
├── models/          # ML models and training
├── notebooks/       # Jupyter notebooks
├── pipelines/       # Data processing pipelines
├── schemas/         # Pydantic data models
├── tests/           # Unit tests
├── utils/           # Utilities (LLM, IO, etc.)
├── dashboard/       # Next.js frontend
└── docs/            # Documentation
```

## API Keys Required

- `GUARDIAN_API_KEY` — The Guardian news API
- `OPENROUTER_API_KEY` — OpenRouter for LLM
- `TAVILY_API_KEY` — Tavily for web search
- `FRED_API_KEY` — Federal Reserve Economic Data
- `POLYGON_API_KEY` — Polygon.io market data

## Sessions Completed

- Session 1-11: Data pipelines, feature engineering, model training, stock ranker, LLM integration
- Session 12: Dashboard with chatbot

## License

MIT
