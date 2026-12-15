import numpy as np
import pandas as pd

from stocksent.evaluation.backtest import run_backtest
from stocksent.evaluation.metrics import clark_west, diebold_mariano, newey_west_var, pesaran_timmermann
from stocksent.evaluation.walkforward import splits


def test_newey_west_zero_lags_is_variance():
    x = np.random.default_rng(0).normal(size=500)
    assert np.isclose(newey_west_var(x, lags=0), x.var())


def test_pt_detects_perfect_and_ignores_noise():
    rng = np.random.default_rng(1)
    y = rng.normal(size=2000)
    assert pesaran_timmermann(y, y)["p"] < 1e-6
    assert pesaran_timmermann(y, rng.normal(size=2000))["p"] > 0.01


def test_clark_west_size_is_reasonable():
    """Under the null (extra predictor is noise) CW should reject ~5% of the time."""
    rng = np.random.default_rng(2)
    rejections = 0
    for _ in range(200):
        y = rng.normal(size=400)
        small = np.zeros(400)
        big = 0.05 * rng.normal(size=400)
        rejections += clark_west(y, small, big, np.arange(400))["p"] < 0.05
    assert rejections / 200 < 0.12


def test_dm_finds_a_real_improvement():
    rng = np.random.default_rng(3)
    signal = rng.normal(size=3000)
    y = 0.3 * signal + rng.normal(size=3000)
    assert diebold_mariano(y, np.zeros(3000), 0.3 * signal, np.arange(3000))["p"] < 0.01


def test_walkforward_splits_never_overlap():
    dates = pd.bdate_range("2020-01-01", periods=300)
    for tr, te in splits(dates, 100, 50, embargo=1):
        assert tr.max() < te.min()
        assert (te.min() - tr.max()).days >= 1


def test_backtest_costs_and_foresight():
    dates = pd.bdate_range("2020-01-01", periods=250)
    rng = np.random.default_rng(4)
    rows = []
    for tk in "AB":
        y = rng.normal(0, 0.01, len(dates))
        rows.append(pd.DataFrame({"date": dates, "ticker": tk, "target": y, "oracle": y,
                                  "noise": rng.normal(size=len(dates))}))
    preds = pd.concat(rows, ignore_index=True)
    free = run_backtest(preds, "oracle", cost_bps=0)
    costly = run_backtest(preds, "oracle", cost_bps=20)
    assert free["sharpe"] > 10
    assert costly["ann_return_pct"] < free["ann_return_pct"]
    assert 0.3 < free["turnover"] < 1.0
    assert abs(run_backtest(preds, "noise", cost_bps=0)["sharpe"]) < 3
