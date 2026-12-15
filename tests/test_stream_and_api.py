import numpy as np
import pandas as pd
import pytest

from stocksent.features import build_panel
from stocksent.models import make_model
from stocksent.sentiment.align import daily_sentiment
from stocksent.stream import OnlinePredictor, replay


@pytest.fixture(scope="module")
def fitted(small_market):
    prices, news = small_market
    panel = build_panel(prices, daily_sentiment(news, prices))
    days = sorted(panel.df["date"].unique())
    cut = days[-15]
    tr = np.flatnonzero(((panel.df["date"] < cut) & panel.df["target"].notna()).to_numpy())
    model = make_model("ridge", "price+sent").fit(panel, tr)
    return prices, news, panel, model, cut


def test_online_matches_batch(fitted):
    prices, news, panel, model, cut = fitted
    live = replay(prices, news[["timestamp", "ticker", "headline"]],
                  OnlinePredictor(model, "price+sent"), last_days=15)
    te = np.flatnonzero((panel.df["date"] >= cut).to_numpy())
    batch = panel.df.loc[te, ["date", "ticker"]].assign(batch=model.predict(panel, te))
    m = live.merge(batch, on=["date", "ticker"])
    assert len(m) == len(batch)
    # tiny differences come from the EWMA-based RSI starting inside the rolling buffer
    np.testing.assert_allclose(m["forecast"], m["batch"], atol=1e-6)


def test_out_of_order_bar_rejected():
    p = OnlinePredictor(make_model("zero"), "price")
    p.add_bar("X", "2024-03-05", 10)
    p.add_bar("X", "2024-03-05", 10.5)  # same day = correction, fine
    with pytest.raises(ValueError):
        p.add_bar("X", "2024-03-04", 9)


def test_api_roundtrip(fitted):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from stocksent.api import create_app

    prices, news, panel, model, _ = fitted
    app = create_app(OnlinePredictor(model, "price+sent"))
    c = TestClient(app)
    first = prices[prices["date"] <= prices["date"].unique()[40]]
    assert c.get("/predict").status_code == 425
    for r in first.itertuples():
        c.post("/bars", json={"ticker": r.ticker, "date": str(r.date.date()), "close": r.close,
                              "volume": float(r.volume)})
    r = c.post("/news", json={"ticker": "NWD", "timestamp": "2016-03-01T10:00:00",
                              "headline": "Northwind beats quarterly earnings estimates"})
    assert r.json()["score"] > 0
    out = c.get("/predict/NWD").json()
    assert out["ticker"] == "NWD" and np.isfinite(out["forecast"])
    assert c.get("/predict/NOPE").status_code == 404
    assert pd.Timestamp(out["date"]) == first["date"].max()
