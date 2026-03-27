from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class NewsRecord(BaseModel):
    """Validated financial news observation paired with next-day excess return."""

    record_id: str = Field(..., min_length=1)
    trade_date: date
    ticker: str = Field(..., min_length=1, max_length=10)
    headline: str = Field(..., min_length=8, max_length=500)
    label: Literal[-1, 0, 1]  # -1 bearish, 0 neutral, +1 bullish
    next_day_excess_return: float = Field(..., gt=-0.5, lt=0.5)


class SentimentRequest(BaseModel):
    headline: str = Field(..., min_length=3, max_length=500)
    ticker: str | None = None


class SentimentResponse(BaseModel):
    label: Literal["bearish", "neutral", "bullish"]
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    probabilities: dict[str, float]
    latency_ms: float


class BatchSentimentRequest(BaseModel):
    headlines: list[str] = Field(..., min_length=1, max_length=500)


class BatchSentimentResponse(BaseModel):
    results: list[SentimentResponse]


class ModelManifest(BaseModel):
    model_version: str
    trained_at_utc: str
    dataset_sha256: str
    n_samples: int
    vocab_size: int
    walk_forward_macro_f1: float
    walk_forward_accuracy: float
    walk_forward_brier: float
