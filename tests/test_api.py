from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fin_nlp.api import create_app


def test_api_health_and_predictions(tmp_path: Path) -> None:
    app = create_app(artifact_dir=tmp_path / "artifacts")
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["walk_forward_macro_f1"] > 0.85

    bull = client.post(
        "/predict",
        json={"headline": "$NVDA beats Q4 EPS estimates by 14% and raises full-year guidance"},
    )
    assert bull.status_code == 200
    assert bull.json()["label"] == "bullish"
    assert bull.json()["sentiment_score"] > 0.3

    bear = client.post(
        "/predict",
        json={"headline": "$CRM misses Q2 revenue consensus and cuts full-year margin guidance"},
    )
    assert bear.status_code == 200
    assert bear.json()["label"] == "bearish"
    assert bear.json()["sentiment_score"] < -0.3

    batch = client.post(
        "/predict/batch",
        json={
            "headlines": [
                "$AAPL schedules Q3 earnings conference call",
                "$META reports record cloud ARR growth of 20%",
            ]
        },
    )
    assert batch.status_code == 200
    assert len(batch.json()["results"]) == 2
