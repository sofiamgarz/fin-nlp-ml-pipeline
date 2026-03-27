from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestReport:
    n_days: int
    gross_ann_return: float
    net_ann_return: float
    ann_volatility: float
    gross_sharpe: float
    net_sharpe: float
    net_sortino: float
    max_drawdown: float
    avg_daily_turnover: float
    total_cost_drag: float


def run_signal_backtest(
    oof_df: pd.DataFrame,
    signal_threshold: float = 0.25,
    cost_bps: float = 5.0,
) -> BacktestReport:
    """Convert out-of-sample sentiment scores into daily cross-sectional long/short PnL.

    For each date, tickers with |sentiment_score| >= threshold receive weights proportional
    to sign(score), normalized to 1.0 gross exposure (0.5 long + 0.5 short when both exist).
    """
    cost_rate = cost_bps / 10_000.0
    grouped = oof_df.sort_values("trade_date").groupby("trade_date", sort=True)

    prev_weights: dict[str, float] = {}
    gross_rets: list[float] = []
    net_rets: list[float] = []
    turnovers: list[float] = []

    for _, day_df in grouped:
        raw: dict[str, float] = {}
        for row in day_df.itertuples(index=False):
            score = float(row.sentiment_score)
            if abs(score) >= signal_threshold:
                raw[str(row.ticker)] = 1.0 if score > 0.0 else -1.0

        gross_exp = sum(abs(v) for v in raw.values())
        weights = {k: v / gross_exp for k, v in raw.items()} if gross_exp > 0.0 else {}

        all_tickers = set(prev_weights) | set(weights)
        turnover = sum(abs(weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
        tx_cost = turnover * cost_rate

        ret_map = {str(r.ticker): float(r.next_day_excess_return) for r in day_df.itertuples()}
        gross_r = sum(w * ret_map.get(t, 0.0) for t, w in weights.items())
        net_r = gross_r - tx_cost

        gross_rets.append(gross_r)
        net_rets.append(net_r)
        turnovers.append(turnover)
        prev_weights = weights

    g_arr = np.asarray(gross_rets, dtype=np.float64)
    n_arr = np.asarray(net_rets, dtype=np.float64)
    n_days = len(n_arr)

    ann_vol = float(np.std(n_arr, ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    gross_ann = float(np.mean(g_arr) * 252.0)
    net_ann = float(np.mean(n_arr) * 252.0)
    gross_sharpe = gross_ann / max(ann_vol, 1e-12)
    net_sharpe = net_ann / max(ann_vol, 1e-12)

    downside = n_arr[n_arr < 0.0]
    down_vol = float(np.std(downside, ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else 1e-12
    net_sortino = net_ann / max(down_vol, 1e-12)

    equity = np.cumprod(1.0 + n_arr)
    peak = np.maximum.accumulate(equity)
    drawdowns = (equity - peak) / peak
    max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

    return BacktestReport(
        n_days=n_days,
        gross_ann_return=round(gross_ann, 4),
        net_ann_return=round(net_ann, 4),
        ann_volatility=round(ann_vol, 4),
        gross_sharpe=round(gross_sharpe, 3),
        net_sharpe=round(net_sharpe, 3),
        net_sortino=round(net_sortino, 3),
        max_drawdown=round(max_dd, 4),
        avg_daily_turnover=round(float(np.mean(turnovers)), 4),
        total_cost_drag=round(float(np.sum(g_arr - n_arr)), 4),
    )
