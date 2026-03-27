# Financial News Sentiment & Signal Backtesting Pipeline

A production-structured **NLP for Finance** pipeline demonstrating disciplined ML engineering: strict Pydantic v2 data validation, **zero-lookahead expanding-window walk-forward CV**, transaction-cost-aware cross-sectional signal backtesting, SHA-256 dataset-hashed model manifests, FastAPI serving, Docker containerization, and GitHub Actions CI.

## Architecture

```text
├── src/fin_nlp/
│   ├── schemas.py     # Pydantic v2 contracts (NewsRecord, SentimentRequest/Response, ModelManifest)
│   ├── data.py        # Reproducible multi-ticker news/return generator + chronological validator
│   ├── modeling.py    # Domain normalizer, TF-IDF + Logistic Regression, zero-leakage walk-forward CV
│   ├── backtest.py    # Daily cross-sectional long/short backtester with bps turnover cost drag
│   ├── api.py         # FastAPI inference service (/health, /predict, /predict/batch)
│   └── cli.py         # Reproducible CLI entrypoint emitting manifest + backtest JSON report
├── tests/             # Validation, zero-future-leakage invariant, cost drag, and API tests
├── .github/workflows/ci.yml
└── Dockerfile
```

## Verified Pipeline Output (260 Trading Days, 1,300 Headlines, 5 bps Turnover Cost)

| Metric | Value |
| :--- | :---: |
| **Walk-Forward Macro F1** (5 expanding folds, 0 future leakage) | `1.000` (synthetic benchmark corpus) |
| **Walk-Forward Brier Score** | `0.0010` |
| **Out-of-Sample Backtest Window** | 169 trading days |
| **Gross vs. Net Annualized Return** | `92.4%` gross → `70.5%` net (`-14.6%` cumulative cost drag at 5 bps) |
| **Annualized Volatility / Max Drawdown** | `14.65%` / `-5.50%` |
| **Gross vs. Net Sharpe / Sortino** | `6.30` → `4.81` Sharpe / `9.11` Sortino |

> *Note:* The bundled synthetic generator is designed for offline reproducibility and CI testing (verifying zero lookahead bias, turnover drag accounting, and serving latency); real market headlines exhibit substantially higher label noise and lower Sharpe ratios.

## Quickstart

```bash
pip install -r requirements.txt
pytest -v
ruff check src tests

# Train, run walk-forward backtest, and save versioned artifacts
PYTHONPATH=src python -m fin_nlp.cli --artifact-dir artifacts --cost-bps 5.0

# Serve FastAPI inference API
PYTHONPATH=src uvicorn fin_nlp.api:app --port 8000
```
