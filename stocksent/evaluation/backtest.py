"""A deliberately simple daily backtest.

Each day, for each stock, go long if the forecast is positive and short if it
is negative, equal weight, rebalanced at the close. Costs are charged on
turnover. That's it: no position sizing tricks, no stop losses, no leverage,
because the point is to see whether the forecasts carry tradeable information
and not to make the equity curve pretty.

Trading at the same close you used to compute features is optimistic (in
practice you'd trade a few minutes before, or at the next open). The cost
parameter is the knob for that; 5 bp per unit turnover is a reasonable floor
for liquid US large caps and too low for anything else.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def positions(preds: pd.DataFrame, col: str, mode: str = "sign") -> pd.DataFrame:
    p = preds.pivot(index="date", columns="ticker", values=col).fillna(0.0)
    if mode == "sign":
        w = np.sign(p)
    elif mode == "xs":
        # market neutral: long the stocks with above-average forecasts, short the rest
        w = np.sign(p.sub(p.mean(axis=1), axis=0))
    elif mode == "long":
        w = (p > 0).astype(float)
    else:
        raise ValueError(mode)
    return w / w.shape[1]


def run_backtest(preds: pd.DataFrame, col: str, cost_bps: float = 5.0, mode: str = "sign") -> dict:
    w = positions(preds, col, mode)
    r = np.expm1(preds.pivot(index="date", columns="ticker", values="target")).reindex_like(w).fillna(0.0)
    gross = (w * r).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    net = gross - turnover * cost_bps / 1e4
    res = summarize(net, turnover)
    res["sharpe_gross"] = summarize(gross, turnover)["sharpe"]
    return {"daily": net, "turnover_series": turnover, **res}


def buy_and_hold(preds: pd.DataFrame) -> dict:
    r = np.expm1(preds.pivot(index="date", columns="ticker", values="target")).fillna(0.0)
    net = r.mean(axis=1)
    return {"daily": net, **summarize(net, pd.Series(0.0, index=net.index))}


def summarize(net: pd.Series, turnover: pd.Series) -> dict:
    T = len(net)
    mu, sd = net.mean(), net.std(ddof=1)
    sr_d = mu / sd if sd > 0 else 0.0
    # Lo (2002) iid standard error of the Sharpe ratio, annualised
    se = np.sqrt((1 + 0.5 * sr_d ** 2) / T) * np.sqrt(ANN)
    eq = (1 + net).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    return {
        "ann_return_pct": 100 * ((1 + net).prod() ** (ANN / T) - 1),
        "ann_vol_pct": 100 * sd * np.sqrt(ANN),
        "sharpe": sr_d * np.sqrt(ANN),
        "sharpe_se": se,
        "max_dd_pct": 100 * dd,
        "turnover": float(turnover.mean()),
    }


def backtest_table(preds: pd.DataFrame, models: list[str], cost_bps: float = 5.0,
                   mode: str = "sign") -> pd.DataFrame:
    rows = {"buy&hold": {k: v for k, v in buy_and_hold(preds).items() if k != "daily"}}
    for m in models:
        if m == "zero":
            continue  # zero forecast -> no positions
        res = run_backtest(preds, m, cost_bps, mode)
        rows[m] = {k: v for k, v in res.items() if k not in ("daily", "turnover_series")}
    cols = ["ann_return_pct", "ann_vol_pct", "sharpe", "sharpe_se", "sharpe_gross", "max_dd_pct", "turnover"]
    return pd.DataFrame(rows).T.reindex(columns=cols)
