from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .backtest import run_signal_backtest
from .data import generate_financial_news_dataset, validate_dataset
from .modeling import train_and_save_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Financial NLP Sentiment & Backtest CLI")
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--n-days", type=int, default=260)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    args = parser.parse_args()

    records = generate_financial_news_dataset(n_days=args.n_days, seed=42)
    df = validate_dataset(records)
    _, manifest, wf = train_and_save_bundle(df, args.artifact_dir)
    bt = run_signal_backtest(wf.oof_predictions, signal_threshold=0.25, cost_bps=args.cost_bps)

    summary = {
        "manifest": manifest.model_dump(),
        "backtest": asdict(bt),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
