"""Main experiment: every model, with and without sentiment, same walk-forward."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..evaluation.backtest import backtest_table, buy_and_hold, run_backtest
from ..evaluation.metrics import forecast_table, sentiment_gain_table
from ..evaluation.walkforward import walk_forward
from ..models import model_label
from ..pipeline import load_data, make_panel, model_specs, score_news


def run(cfg: dict) -> dict:
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    ev = cfg["eval"]

    prices, news = load_data(cfg)
    print(f"{prices['ticker'].nunique()} tickers, {prices['date'].nunique()} days, {len(news):,} headlines")
    scored = score_news(news, cfg)
    panel = make_panel(prices, scored, cfg)

    specs = model_specs(cfg)
    labels = [model_label(m, fs) for m, fs in specs]
    print("walk-forward:")
    preds = walk_forward(panel, specs, ev["min_train"], ev["step"], ev["embargo"])
    preds.to_csv(out / "predictions.csv.gz", index=False)

    ft = forecast_table(preds, labels)
    sg = sentiment_gain_table(preds)
    bt = backtest_table(preds, labels, ev["cost_bps"], "sign")
    bt_xs = backtest_table(preds, labels, ev["cost_bps"], "xs").drop(index=["buy&hold", "mean"], errors="ignore")

    res = {
        "n_test_days": int(preds["date"].nunique()),
        "test_start": str(preds["date"].min().date()),
        "test_end": str(preds["date"].max().date()),
        "headline_corr_with_next_return": _headline_ic(panel),
        "forecast": ft.round(4).reset_index().to_dict("records"),
        "sentiment_gain": sg.round(4).reset_index().to_dict("records"),
        "backtest_sign": bt.round(3).reset_index().to_dict("records"),
        "backtest_xs": bt_xs.round(3).reset_index().to_dict("records"),
    }
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    _write_md(out / "results.md", res, ft, sg, bt, bt_xs, ev["cost_bps"])
    _plot_equity(preds, labels, ev["cost_bps"], out / "equity_curves.png")
    _plot_r2(ft, out / "r2_oos.png")
    print((out / "results.md").read_text())
    return res


def _headline_ic(panel) -> float:
    """Rank correlation of the decayed sentiment with next-day return, whole sample."""
    d = panel.df
    if "sent_ewm" not in d:
        return float("nan")
    return float(d[["sent_ewm", "target"]].dropna().corr("spearman").iloc[0, 1])


def _write_md(path, res, ft, sg, bt, bt_xs, cost):
    lines = [f"Test period: {res['test_start']} to {res['test_end']} ({res['n_test_days']} days)", "",
             "Forecast accuracy (bp = basis points of daily log return; DM test vs zero forecast)", "",
             to_md(ft), ""]
    if len(sg):
        lines += ["Does sentiment help? (Clark-West test, price-only vs price+sentiment)", "",
                  to_md(sg, 4), ""]
    lines += [f"Long/short by sign of forecast, {cost:g} bp costs", "", to_md(bt, 2), "",
              f"Market-neutral (cross-sectional), {cost:g} bp costs", "", to_md(bt_xs, 2), ""]
    path.write_text("\n".join(lines))


def _plot_equity(preds, labels, cost, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bh = buy_and_hold(preds)["daily"]
    ax.plot(bh.index, (1 + bh).cumprod(), color="0.6", lw=1.2, label="buy & hold (equal weight)")
    colors = iter(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
                   "#17becf", "#bcbd22", "#000000"])
    for lab in labels:
        if lab in ("zero", "mean"):
            continue
        d = run_backtest(preds, lab, cost)["daily"]
        ls = "-" if "sent" in lab else "--"
        ax.plot(d.index, (1 + d).cumprod(), lw=1.1, ls=ls, label=lab, color=next(colors))
    ax.set_ylabel("growth of $1")
    ax.set_title(f"Sign strategy, {cost:g} bp per unit turnover (dashed = price only)")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_r2(ft, path):
    d = ft.drop(index="zero", errors="ignore")["r2_oos_pct"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = ["#2b7bba" if "sent" in i else "#9aa5b1" for i in d.index]
    ax.barh(d.index, d.values, color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("out-of-sample R² vs zero forecast (%)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def to_md(df: pd.DataFrame, digits: int = 3) -> str:
    """Markdown table without pulling in tabulate."""
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" if df[c].dtype == object else "---:" for c in df.columns) + "|"
    body = []
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])
