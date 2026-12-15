import pytest

from stocksent.data.synthetic import SimConfig, simulate
from stocksent.sentiment.lexicon import LexiconScorer


@pytest.fixture(scope="session")
def small_market():
    prices, news = simulate(SimConfig(n_days=400, tickers=("NWD", "HLV", "KST"), seed=3))
    news["score"] = LexiconScorer().score(news["headline"])
    return prices, news
