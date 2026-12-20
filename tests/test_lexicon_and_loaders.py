import pandas as pd

from stocksent.data.loaders import load_news, load_prices
from stocksent.sentiment.lexicon import score_text


def test_lexicon_signs():
    assert score_text("Acme beats estimates and raises guidance") > 0.3
    assert score_text("Acme misses estimates, cuts guidance") < -0.3
    assert score_text("Acme to hold annual meeting") == 0.0


def test_negation():
    assert score_text("Acme sees no growth this year") < 0
    assert score_text("Acme reports no losses") > 0


def test_news_loader_converts_utc_to_eastern(tmp_path):
    f = tmp_path / "n.csv"
    pd.DataFrame({"Date": ["2024-03-05 21:30:00+00:00"], "Stock_symbol": ["X"],
                  "Article_title": ["Acme beats"]}).to_csv(f, index=False)
    n = load_news(f, {"timestamp": "Date", "ticker": "Stock_symbol", "headline": "Article_title"})
    assert n["timestamp"].iloc[0] == pd.Timestamp("2024-03-05 16:30")  # EST, after the close


def test_date_only_news_gets_pessimistic_time(tmp_path):
    f = tmp_path / "n.csv"
    pd.DataFrame({"timestamp": ["2024-03-05", "2024-03-06"], "ticker": "X",
                  "headline": ["a", "b"]}).to_csv(f, index=False)
    n = load_news(f)
    assert (n["timestamp"].dt.hour == 12).all()


def test_price_loader_prefers_adjusted_close(tmp_path):
    f = tmp_path / "p.csv"
    pd.DataFrame({"Date": ["2024-03-05", "2024-03-05"], "Ticker": ["X", "X"],
                  "Close": [10, 11], "Adj Close": [5, 5.5]}).to_csv(f, index=False)
    p = load_prices(f)
    assert len(p) == 1 and p["close"].iloc[0] == 5.5


def test_synthetic_headlines_fall_inside_price_history():
    # pandas 3 builds microsecond indexes by default; headline times must not collapse to 1970
    from stocksent.data.synthetic import SimConfig, simulate

    prices, news = simulate(SimConfig(n_days=60, seed=1))
    first, last = prices["date"].min(), prices["date"].max()
    assert news["timestamp"].min() >= first - pd.Timedelta(days=11)
    assert news["timestamp"].max() <= last + pd.Timedelta(days=1)
