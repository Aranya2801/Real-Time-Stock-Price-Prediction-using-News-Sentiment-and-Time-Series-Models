"""How many years of data do you need to detect a news effect of a given size?

For each (effect size, sample length) pair this simulates many markets, runs
ridge with and without sentiment through the walk-forward, and records how
often the Clark-West test rejects at 5%. At effect = 0 the rejection rate is
the test's actual size, which should come out near 5%.

The effect parameter b is the correlation between today's latent news state
and tomorrow's standardised return. For orientation: b = 0.05 means the best
possible forecast has an R^2 of 0.25%, which is already more than most
published daily-horizon results that survive out of sample.
"""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..data.synthetic import SimConfig, simulate
from ..evaluation.backtest import run_backtest
from ..evaluation.metrics import clark_west
from ..evaluation.walkforward import walk_forward
from ..features import build_panel
from ..sentiment.align import daily_sentiment
from ..sentiment.lexicon import LexiconScorer

EFFECTS = (0.0, 0.03, 0.05, 0.08, 0.12)
YEARS = (2, 4, 8, 16)
TRAIN_YEARS = 2  # first two years are only for training; test length = years - 2


def one_run(args):
    effect, years, seed = args
    n_days = 252 * (years + TRAIN_YEARS)
    prices, news = simulate(SimConfig(n_days=n_days, effect=effect, seed=seed))
    news["score"] = LexiconScorer().score(news["headline"])
    panel = build_panel(prices, daily_sentiment(news, prices))
    preds = walk_forward(panel, [("ridge", "price"), ("ridge", "price+sent")],
                         min_train=252 * TRAIN_YEARS - 21, step=126, verbose=False)
    cw = clark_west(preds["target"], preds["ridge[price]"], preds["ridge[price+sent]"], preds["date"])
    s_small = run_backtest(preds, "ridge[price]")["sharpe"]
    s_big = run_backtest(preds, "ridge[price+sent]")["sharpe"]
    return {"effect": effect, "test_years": years, "seed": seed, "cw_stat": cw["stat"],
            "cw_p": cw["p"], "sharpe_price": s_small, "sharpe_sent": s_big}


def run(out_dir="reports/power", n_seeds=30, null_seeds=130, effects=EFFECTS, years=YEARS, workers=2):
    """Runs are cached in power_runs.csv, so re-running only does what's missing.

    The no-effect cells get more seeds (`null_seeds`) because they are used to
    measure the test's real size and to size-adjust the critical value.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(e, y, s) for e, y in itertools.product(effects, years)
            for s in range(null_seeds if e == 0 else n_seeds)]
    cache = out / "power_runs.csv"
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["effect", "test_years", "seed"])
    have = set(zip(done["effect"].astype(float), done["test_years"].astype(int), done["seed"].astype(int)))
    todo = [j for j in jobs if (float(j[0]), j[1], j[2]) not in have]
    print(f"{len(jobs)} simulated markets, {len(todo)} still to run")
    rows = done.to_dict("records")
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one_run, todo, chunksize=2)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)}")
                pd.DataFrame(rows).to_csv(cache, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)

    # size-adjusted critical value: 95th percentile of the CW statistic when
    # there is no effect, separately for each sample length
    crit = df[df["effect"] == 0].groupby("test_years")["cw_stat"].quantile(0.95)
    df["crit_adj"] = df["test_years"].map(crit)
    summary = (df.assign(reject=df["cw_p"] < 0.05, reject_adj=df["cw_stat"] > df["crit_adj"],
                         sent_better=df["sharpe_sent"] > df["sharpe_price"],
                         sharpe_diff=df["sharpe_sent"] - df["sharpe_price"])
                 .groupby(["effect", "test_years"])
                 .agg(runs=("seed", "size"), rejection_rate=("reject", "mean"),
                      size_adjusted_power=("reject_adj", "mean"),
                      sharpe_gain_median=("sharpe_diff", "median"),
                      sent_beats_price_sharpe=("sent_better", "mean"))
                 .reset_index())
    summary["crit_adj"] = summary["test_years"].map(crit)
    summary.to_csv(out / "power_summary.csv", index=False)
    (out / "power_summary.json").write_text(json.dumps(summary.to_dict("records"), indent=1, default=float))
    _plot(summary, out / "power_curves.png", n_seeds, null_seeds)
    print(summary.to_string(index=False))
    return summary


def _plot(s, path, n_seeds, null_seeds):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col, title in zip(axes, ["rejection_rate", "size_adjusted_power"],
                              ["nominal 5% test (p < 0.05)", "size-adjusted (critical value from no-effect runs)"]):
        for y, g in s.groupby("test_years"):
            ax.plot(g["effect"], 100 * g[col], marker="o", label=f"{y} test years")
        ax.axhline(5, color="k", lw=0.7, ls=":")
        ax.set_xlabel("true news effect b")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("% of simulated markets where CW rejects")
    axes[0].legend(frameon=False)
    fig.suptitle(f"Power to detect a sentiment effect ({n_seeds} simulated markets per point, "
                 f"{null_seeds} at b = 0; 4 stocks each)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
