from __future__ import annotations

import hashlib
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .schemas import NewsRecord

_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "CRM", "ADBE", "ORCL", "SAP"]

_BULLISH_TEMPLATES = [
    "{ticker} beats Q{q} EPS estimates by {pct}% and raises full-year revenue guidance",
    "{ticker} reports record cloud ARR growth of {pct}% with expanding operating margins",
    "{ticker} announces accretive strategic acquisition expected to lift EBITDA by {pct}%",
    "Analysts upgrade {ticker} to Overweight citing accelerating enterprise adoption",
    "{ticker} delivers strong free cash flow surge and expands share repurchase program",
    "{ticker} surpasses subscriber retention targets as pricing tier uplift boosts ARPU",
]

_BEARISH_TEMPLATES = [
    "{ticker} misses Q{q} revenue consensus and cuts full-year operating margin guidance",
    "Regulators launch antitrust probe into {ticker} core licensing practices",
    "{ticker} warns of enterprise churn acceleration and {pct}% slowdown in billings",
    "Analysts downgrade {ticker} to Underweight on rising leverage and debt refinancing risk",
    "{ticker} posts unexpected GAAP loss amid restructuring charges and weaker demand",
    "{ticker} flags supply constraints and delays flagship product rollout by two quarters",
]

_NEUTRAL_TEMPLATES = [
    "{ticker} schedules Q{q} earnings conference call and investor day presentation",
    "{ticker} appoints new independent director to audit and risk committee",
    "{ticker} files quarterly Form 10-Q report with unchanged capital allocation policy",
    "Sector round-up: {ticker} trades in line with software peers ahead of macro CPI print",
    "{ticker} publishes annual sustainability and governance disclosure report",
    "{ticker} renews standard multi-year cloud infrastructure framework agreement",
]


def generate_financial_news_dataset(
    n_days: int = 260,
    seed: int = 42,
    start_date: date = date(2025, 1, 2),
) -> list[NewsRecord]:
    """Generate a reproducible multi-ticker corpus with realistic signal-to-noise returns."""
    rng = np.random.default_rng(seed)
    records: list[NewsRecord] = []
    rec_idx = 0
    cur_date = start_date

    for _ in range(n_days):
        while cur_date.weekday() >= 5:
            cur_date += timedelta(days=1)

        # Sample 5 tickers with news on each trading day
        chosen = rng.choice(_TICKERS, size=5, replace=False)
        for ticker in chosen:
            label = int(rng.choice([-1, 0, 1], p=[0.30, 0.40, 0.30]))
            q = int(rng.integers(1, 5))
            pct = int(rng.integers(3, 24))
            if label == 1:
                tmpl = str(rng.choice(_BULLISH_TEMPLATES))
                # Realistic noisy equity return: small positive alpha + 1.5% daily idio vol
                ret = float(rng.normal(0.0042, 0.014))
            elif label == -1:
                tmpl = str(rng.choice(_BEARISH_TEMPLATES))
                ret = float(rng.normal(-0.0042, 0.014))
            else:
                tmpl = str(rng.choice(_NEUTRAL_TEMPLATES))
                ret = float(rng.normal(0.0, 0.012))

            headline = tmpl.format(ticker=f"${ticker}", q=q, pct=pct)
            # Inject realistic lexical variation so TF-IDF must generalize beyond exact templates
            suffix = str(
                rng.choice(
                    [
                        "",
                        " in pre-market trading",
                        " following management commentary",
                        " ahead of quarterly rebalance",
                        " per SEC filing",
                    ]
                )
            )
            ret = float(np.clip(ret, -0.25, 0.25))
            rec_idx += 1
            records.append(
                NewsRecord(
                    record_id=f"NEWS-{rec_idx:06d}",
                    trade_date=cur_date,
                    ticker=str(ticker),
                    headline=headline + suffix,
                    label=label,  # type: ignore[arg-type]
                    next_day_excess_return=round(ret, 6),
                )
            )

        cur_date += timedelta(days=1)

    return records


def validate_dataset(records: list[NewsRecord]) -> pd.DataFrame:
    """Validate uniqueness, chronological ordering, and class balance; return DataFrame."""
    if not records:
        raise ValueError("Dataset cannot be empty.")

    ids = [r.record_id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate record_id detected.")

    df = pd.DataFrame([r.model_dump() for r in records])
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    if not df["trade_date"].is_monotonic_increasing:
        raise ValueError("Dataset trade_date must be monotonically non-decreasing.")

    counts = df["label"].value_counts()
    if len(counts) < 3:
        raise ValueError("Dataset must contain bearish (-1), neutral (0), and bullish (+1) labels.")

    return df


def compute_dataset_sha256(df: pd.DataFrame) -> str:
    payload = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
