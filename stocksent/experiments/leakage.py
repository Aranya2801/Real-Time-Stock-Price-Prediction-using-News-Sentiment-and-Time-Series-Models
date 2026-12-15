"""How much does attaching headlines to the wrong day inflate results?

Runs the same models under the two alignment rules from sentiment/align.py, on
a market where news really does predict returns and on one where it doesn't.
If the "calendar" alignment shows skill on the no-effect market, that skill is
pure leakage.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..evaluation.backtest import run_backtest
from ..evaluation.metrics import forecast_table
from ..evaluation.walkforward import walk_forward
from ..pipeline import load_data, make_panel, score_news
from .compare import to_md

SPECS = [("ridge", "price"), ("ridge", "price+sent"), ("hgb", "price+sent")]


def run(cfg: dict, effects=(0.0, 0.08)) -> pd.DataFrame:
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    ev = cfg["eval"]
    rows = []
    synthetic = cfg["data"].get("source", "synthetic") == "synthetic"
    for eff in effects if synthetic else (None,):
        c = deepcopy(cfg)
        if eff is not None:
            c["synthetic"]["effect"] = eff
        prices, news = load_data(c)
        scored = score_news(news, c)
        for align in ("cutoff", "calendar"):
            panel = make_panel(prices, scored, c, align=align)
            print(f"effect={eff} align={align}")
            preds = walk_forward(panel, SPECS, ev["min_train"], ev["step"], ev["embargo"])
            ft = forecast_table(preds, ["ridge[price]", "ridge[price+sent]", "hgb[price+sent]"])
            for m in ft.index:
                bt = run_backtest(preds, m, ev["cost_bps"])
                rows.append({"true_effect": eff, "align": align, "model": m,
                             "hit_rate_pct": ft.loc[m, "hit_rate_pct"],
                             "r2_oos_pct": ft.loc[m, "r2_oos_pct"],
                             "sharpe": bt["sharpe"], "ann_return_pct": bt["ann_return_pct"]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "leakage.csv", index=False)
    (out / "leakage.md").write_text(to_md(res.set_index(["true_effect", "align", "model"]), 2))
    (out / "leakage.json").write_text(json.dumps(res.to_dict("records"), indent=1, default=float))
    _plot(res, out / "leakage.png")
    print(to_md(res.set_index(["true_effect", "align", "model"]), 2))
    return res


def _plot(res, path):
    d = res[res["model"] == "ridge[price+sent]"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
    for ax, col, lab in zip(axes, ["hit_rate_pct", "sharpe"], ["directional hit rate (%)", "Sharpe (net)"]):
        piv = d.pivot(index="true_effect", columns="align", values=col)
        piv.index = [f"news effect = {e}" for e in piv.index]
        piv[["cutoff", "calendar"]].plot.bar(ax=ax, rot=0, color=["#2b7bba", "#d6604d"])
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("")
        if col == "hit_rate_pct":
            ax.axhline(50, color="k", lw=0.7)
            ax.set_ylim(45, max(60, piv.values.max() + 6))
        else:
            ax.set_ylim(min(-1.5, piv.values.min() - 0.5), piv.values.max() + 2.5)
        ax.legend(title="alignment", fontsize=8, title_fontsize=8, frameon=True, loc="upper left")
    fig.suptitle("ridge[price+sent]: correct vs same-day headline alignment", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
