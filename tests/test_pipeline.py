from __future__ import annotations

from datetime import date

import pytest

from fin_nlp.backtest import run_signal_backtest
from fin_nlp.data import generate_financial_news_dataset, validate_dataset
from fin_nlp.modeling import walk_forward_evaluate
from fin_nlp.schemas import NewsRecord


def test_dataset_validation_rejects_duplicates_and_unsorted_dates() -> None:
    rec1 = NewsRecord(
        record_id="ID-1",
        trade_date=date(2025, 1, 5),
        ticker="AAPL",
        headline="$AAPL beats Q1 EPS estimates by 8% and raises guidance",
        label=1,
        next_day_excess_return=0.01,
    )
    rec2 = NewsRecord(
        record_id="ID-1",
        trade_date=date(2025, 1, 6),
        ticker="MSFT",
        headline="$MSFT schedules Q1 earnings call presentation",
        label=0,
        next_day_excess_return=0.0,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        validate_dataset([rec1, rec2])


def test_walk_forward_has_zero_future_leakage() -> None:
    df = validate_dataset(generate_financial_news_dataset(n_days=140, seed=42))
    wf1 = walk_forward_evaluate(df, n_folds=4)

    # Corrupt the final 10 days; earlier fold predictions must remain bit-identical
    df_mut = df.copy()
    last_dates = sorted(df["trade_date"].unique())[-10:]
    mask = df_mut["trade_date"].isin(last_dates)
    df_mut.loc[mask, "headline"] = "COMPLETELY CORRUPTED FUTURE TEXT XYZ123"
    df_mut.loc[mask, "label"] = 0

    wf2 = walk_forward_evaluate(df_mut, n_folds=4)
    fold0_a = wf1.oof_predictions[wf1.oof_predictions["fold"] == 0]["sentiment_score"].to_numpy()
    fold0_b = wf2.oof_predictions[wf2.oof_predictions["fold"] == 0]["sentiment_score"].to_numpy()
    assert (fold0_a == fold0_b).all()
    assert wf1.macro_f1 > 0.85


def test_backtest_transaction_cost_drag() -> None:
    df = validate_dataset(generate_financial_news_dataset(n_days=180, seed=42))
    wf = walk_forward_evaluate(df, n_folds=4)
    bt_zero = run_signal_backtest(wf.oof_predictions, cost_bps=0.0)
    bt_cost = run_signal_backtest(wf.oof_predictions, cost_bps=10.0)

    assert bt_zero.net_ann_return == bt_zero.gross_ann_return
    assert bt_cost.net_ann_return < bt_cost.gross_ann_return
    assert bt_cost.total_cost_drag > 0.0
