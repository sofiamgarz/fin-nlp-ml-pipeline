from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI
from sklearn.pipeline import Pipeline

from .data import generate_financial_news_dataset, validate_dataset
from .modeling import load_model_bundle, train_and_save_bundle
from .schemas import (
    BatchSentimentRequest,
    BatchSentimentResponse,
    ModelManifest,
    SentimentRequest,
    SentimentResponse,
)

_LABEL_NAMES = {-1: "bearish", 0: "neutral", 1: "bullish"}


def create_app(artifact_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Financial NLP Sentiment & Signal Service", version="1.0.0")
    model_dir = artifact_dir or Path(os.getenv("FIN_NLP_ARTIFACT_DIR", "artifacts"))

    state: dict[str, Pipeline | ModelManifest | None] = {"pipe": None, "manifest": None}

    def _ensure_loaded() -> tuple[Pipeline, ModelManifest]:
        if state["pipe"] is None or state["manifest"] is None:
            if (model_dir / "model.joblib").exists():
                pipe, manifest = load_model_bundle(model_dir)
            else:
                df = validate_dataset(generate_financial_news_dataset())
                pipe, manifest, _ = train_and_save_bundle(df, model_dir)
            state["pipe"] = pipe
            state["manifest"] = manifest
        return state["pipe"], state["manifest"]  # type: ignore[return-value]

    def _score_one(headline: str) -> SentimentResponse:
        t0 = time.perf_counter()
        pipe, _ = _ensure_loaded()
        probs = pipe.predict_proba([headline])[0]
        classes = list(pipe.classes_)
        prob_map = {
            _LABEL_NAMES[int(c)]: round(float(p), 4)
            for c, p in zip(classes, probs, strict=True)
        }
        pred_cls = int(classes[int(probs.argmax())])
        score = float(prob_map["bullish"] - prob_map["bearish"])
        return SentimentResponse(
            label=_LABEL_NAMES[pred_cls],  # type: ignore[arg-type]
            sentiment_score=round(score, 4),
            probabilities=prob_map,
            latency_ms=round((time.perf_counter() - t0) * 1e3, 3),
        )

    @app.get("/health")
    def health() -> dict[str, object]:
        _, manifest = _ensure_loaded()
        return {
            "status": "ok",
            "model_version": manifest.model_version,
            "vocab_size": manifest.vocab_size,
            "walk_forward_macro_f1": manifest.walk_forward_macro_f1,
        }

    @app.post("/predict", response_model=SentimentResponse)
    def predict(req: SentimentRequest) -> SentimentResponse:
        return _score_one(req.headline)

    @app.post("/predict/batch", response_model=BatchSentimentResponse)
    def predict_batch(req: BatchSentimentRequest) -> BatchSentimentResponse:
        return BatchSentimentResponse(results=[_score_one(h) for h in req.headlines])

    return app


app = create_app()
