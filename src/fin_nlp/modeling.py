from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score
from sklearn.pipeline import Pipeline

from .data import compute_dataset_sha256
from .schemas import ModelManifest

_TICKER_RE = re.compile(r"\$[A-Z]{1,6}\b")
_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?%")
_NEGATION_RE = re.compile(r"\b(not|no|never|below|under)\s+(\w+)", re.IGNORECASE)


def normalize_financial_headline(text: str) -> str:
    """Domain-specific normalizer preserving tickers, percentages, and negation bigrams."""
    cleaned = _TICKER_RE.sub(" TICKER_SYM ", text)
    cleaned = _PCT_RE.sub(" PCT_VAL ", cleaned)
    cleaned = _NEGATION_RE.sub(r"\1_\2", cleaned)
    return cleaned.lower().strip()


def build_sentiment_pipeline() -> Pipeline:
    """Create a fast, calibrated TF-IDF + L2 Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_financial_headline,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=4000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


@dataclass(frozen=True)
class WalkForwardResult:
    oof_predictions: pd.DataFrame
    macro_f1: float
    accuracy: float
    brier_score: float
    fold_metrics: list[dict[str, float]]


def walk_forward_evaluate(
    df: pd.DataFrame,
    n_folds: int = 5,
    min_train_fraction: float = 0.35,
) -> WalkForwardResult:
    """Strictly causal expanding-window walk-forward CV by unique trade dates.

    Guarantees that TF-IDF vocabularies and classifier weights are NEVER fit on future dates.
    """
    unique_dates = np.sort(df["trade_date"].unique())
    n_dates = len(unique_dates)
    min_train_idx = max(10, int(n_dates * min_train_fraction))
    remaining = n_dates - min_train_idx
    fold_size = max(5, remaining // n_folds)

    oof_frames: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, float]] = []

    for fold in range(n_folds):
        train_end = min_train_idx + fold * fold_size
        val_end = n_dates if fold == n_folds - 1 else min(n_dates, train_end + fold_size)
        if train_end >= n_dates or val_end <= train_end:
            break

        train_cutoff = unique_dates[train_end - 1]
        val_start = unique_dates[train_end]
        val_cutoff = unique_dates[val_end - 1]
        assert train_cutoff < val_start, "Temporal leakage detected!"

        train_df = df[df["trade_date"] <= train_cutoff]
        val_df = df[(df["trade_date"] >= val_start) & (df["trade_date"] <= val_cutoff)].copy()

        pipe = build_sentiment_pipeline()
        pipe.fit(train_df["headline"], train_df["label"])

        probs = pipe.predict_proba(val_df["headline"])
        classes = list(pipe.classes_)
        idx_bear = classes.index(-1)
        idx_neut = classes.index(0)
        idx_bull = classes.index(1)

        preds = pipe.predict(val_df["headline"])
        val_df["pred_label"] = preds
        val_df["p_bearish"] = probs[:, idx_bear]
        val_df["p_neutral"] = probs[:, idx_neut]
        val_df["p_bullish"] = probs[:, idx_bull]
        val_df["sentiment_score"] = probs[:, idx_bull] - probs[:, idx_bear]
        val_df["fold"] = fold

        fold_f1 = float(f1_score(val_df["label"], preds, average="macro"))
        fold_acc = float(accuracy_score(val_df["label"], preds))
        fold_metrics.append({"fold": float(fold), "macro_f1": fold_f1, "accuracy": fold_acc})
        oof_frames.append(val_df)

    oof = pd.concat(oof_frames, ignore_index=True)
    macro_f1 = float(f1_score(oof["label"], oof["pred_label"], average="macro"))
    acc = float(accuracy_score(oof["label"], oof["pred_label"]))
    # Multiclass Brier score averaged across the 3 classes
    y_true = oof["label"].to_numpy()
    brier = float(
        np.mean(
            [
                brier_score_loss((y_true == -1).astype(int), oof["p_bearish"]),
                brier_score_loss((y_true == 0).astype(int), oof["p_neutral"]),
                brier_score_loss((y_true == 1).astype(int), oof["p_bullish"]),
            ]
        )
    )
    return WalkForwardResult(
        oof_predictions=oof,
        macro_f1=round(macro_f1, 4),
        accuracy=round(acc, 4),
        brier_score=round(brier, 4),
        fold_metrics=fold_metrics,
    )


def train_and_save_bundle(
    df: pd.DataFrame,
    artifact_dir: Path,
    model_version: str = "1.0.0",
) -> tuple[Pipeline, ModelManifest, WalkForwardResult]:
    """Run walk-forward evaluation, refit final model on full validated corpus, and persist."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    wf = walk_forward_evaluate(df)
    final_pipe = build_sentiment_pipeline()
    final_pipe.fit(df["headline"], df["label"])

    vocab_size = len(final_pipe.named_steps["tfidf"].vocabulary_)
    manifest = ModelManifest(
        model_version=model_version,
        trained_at_utc=datetime.now(UTC).isoformat(),
        dataset_sha256=compute_dataset_sha256(df),
        n_samples=len(df),
        vocab_size=vocab_size,
        walk_forward_macro_f1=wf.macro_f1,
        walk_forward_accuracy=wf.accuracy,
        walk_forward_brier=wf.brier_score,
    )

    joblib.dump(final_pipe, artifact_dir / "model.joblib")
    (artifact_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return final_pipe, manifest, wf


def load_model_bundle(artifact_dir: Path) -> tuple[Pipeline, ModelManifest]:
    pipe = joblib.load(artifact_dir / "model.joblib")
    manifest = ModelManifest.model_validate(
        json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    return pipe, manifest
