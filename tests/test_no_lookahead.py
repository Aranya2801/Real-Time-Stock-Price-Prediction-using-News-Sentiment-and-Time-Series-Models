"""Scramble everything after day D; nothing known at D's close may change."""
import numpy as np
import pandas as pd
import pytest

from stocksent.features import build_panel
from stocksent.models import make_model
from stocksent.sentiment.align import daily_sentiment


def _scramble_future(prices, news, D):
    rng = np.random.default_rng(99)
    p = prices.copy()
    late = p["date"] > D
    p.loc[late, "close"] *= np.exp(rng.normal(0, 0.05, late.sum()))
    p.loc[late, "volume"] = rng.integers(1, 10**7, late.sum())
    n = news.copy()
    after_close = n["timestamp"] >= D + pd.Timedelta(hours=16)
    n.loc[after_close, "score"] = rng.uniform(-1, 1, after_close.sum())
    return p, n


@pytest.fixture(scope="module")
def two_panels(small_market):
    prices, news = small_market
    D = pd.Timestamp(sorted(prices["date"].unique())[300])
    p2, n2 = _scramble_future(prices, news, D)
    a = build_panel(prices, daily_sentiment(news, prices))
    b = build_panel(p2, daily_sentiment(n2, p2))
    return a, b, D


def test_features_identical_up_to_D(two_panels):
    a, b, D = two_panels
    cols = a.price_cols + a.sent_cols
    fa = a.df[a.df["date"] <= D][cols].to_numpy()
    fb = b.df[b.df["date"] <= D][cols].to_numpy()
    np.testing.assert_allclose(fa, fb, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name,fs", [("arima", "price"), ("ridge", "price+sent"),
                                     ("hgb", "price+sent"), ("lstm", "price+sent")])
def test_forecasts_identical_up_to_D(two_panels, name, fs):
    a, b, D = two_panels
    kw = {"epochs": 2} if name == "lstm" else {}
    train = np.flatnonzero((a.df["date"] < D - pd.Timedelta(days=40)).to_numpy())
    test = np.flatnonzero(((a.df["date"] >= D - pd.Timedelta(days=30)) & (a.df["date"] <= D)).to_numpy())
    pa = make_model(name, fs, **kw).fit(a, train).predict(a, test)
    pb = make_model(name, fs, **kw).fit(b, train).predict(b, test)
    np.testing.assert_allclose(pa, pb, rtol=1e-6, atol=1e-9)
