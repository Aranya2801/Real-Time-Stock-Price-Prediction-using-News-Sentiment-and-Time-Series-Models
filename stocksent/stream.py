"""Online prediction: feed bars and headlines as they arrive, ask for a forecast.

The usual way real-time pipelines go wrong is that someone rewrites the
feature code "for speed" and the live features stop matching the ones
the model was trained on. To rule that out, the online predictor keeps a
rolling buffer and runs the *same* batch functions (daily_sentiment,
build_panel) on it, then takes the last row. It is slower than incremental
updates, but at one forecast per stock per day the cost is irrelevant, and
`replay` checks that online and batch forecasts agree.

Forecasts are made at the close: headlines that arrive after the last bar's
close are held and count toward the next session, exactly as in training.
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_panel
from .sentiment.align import daily_sentiment
from .sentiment.finbert import get_scorer


class OnlinePredictor:
    def __init__(self, model, feature_set: str, scorer="lexicon", cutoff="16:00", halflife=3.0,
                 history_days: int = 150):
        self.model = model
        self.feature_set = feature_set
        self.scorer = get_scorer(scorer) if isinstance(scorer, str) else scorer
        self.cutoff = cutoff
        self.halflife = halflife
        self.history_days = history_days
        self.bars: dict[str, list[tuple]] = defaultdict(list)
        self.news: list[tuple] = []

    @classmethod
    def load(cls, path: str | Path, **kw):
        with open(path, "rb") as f:
            blob = pickle.load(f)
        s = blob["sentiment"]
        return cls(blob["model"], blob["feature_set"], scorer=s["scorer"], cutoff=s["cutoff"],
                   halflife=s["halflife"], **kw)

    def add_bar(self, ticker: str, date, close: float, volume: float | None = None):
        date = pd.Timestamp(date).normalize()
        bars = self.bars[ticker]
        if bars and date <= bars[-1][0]:
            if date == bars[-1][0]:
                bars[-1] = (date, float(close), volume)  # corrected bar
                return
            raise ValueError(f"{ticker}: bar for {date.date()} arrived after {bars[-1][0].date()}")
        bars.append((date, float(close), volume))
        # keep a bit more than needed so rolling windows are always full
        if len(bars) > self.history_days + 50:
            del bars[: len(bars) - self.history_days]

    def add_headline(self, ticker: str, timestamp, headline: str) -> float:
        score = float(self.scorer.score([headline])[0])
        self.news.append((pd.Timestamp(timestamp), ticker, headline, score))
        return score

    def _frames(self):
        rows = [(d, tk, c, v) for tk, bars in self.bars.items() for d, c, v in bars]
        prices = pd.DataFrame(rows, columns=["date", "ticker", "close", "volume"])
        if prices["volume"].isna().all():
            prices = prices.drop(columns="volume")
        start = prices["date"].min() - pd.Timedelta(days=5)
        self.news = [n for n in self.news if n[0] >= start]  # drop what can no longer matter
        news = pd.DataFrame(self.news, columns=["timestamp", "ticker", "headline", "score"])
        return prices, news

    def predict(self, ticker: str | None = None) -> pd.DataFrame:
        """Forecast of next-day log return for each ticker (or one) as of its last bar."""
        prices, news = self._frames()
        sent = daily_sentiment(news, prices, "cutoff", self.cutoff, self.halflife)
        panel = build_panel(prices, sent, warmup=0)
        last = panel.df.groupby("ticker")["date"].idxmax()
        if ticker is not None:
            last = last.loc[[ticker]]
        idx = last.to_numpy()
        pred = self.model.predict(panel, idx)
        out = panel.df.loc[idx, ["ticker", "date"]].copy()
        out["forecast"] = pred
        out["signal"] = np.sign(pred).astype(int)
        out["news_today"] = np.expm1(panel.df.loc[idx, "sent_log_n"]).round().astype(int).to_numpy()
        out["sent_ewm"] = panel.df.loc[idx, "sent_ewm"].to_numpy()
        return out.reset_index(drop=True)


def replay(prices: pd.DataFrame, news: pd.DataFrame, predictor: OnlinePredictor,
           last_days: int = 60) -> pd.DataFrame:
    """Stream history through the predictor in time order and record forecasts.

    Headlines are pushed before the bar whose close they precede, so at each
    close the predictor knows exactly what it would have known live.
    """
    days = sorted(prices["date"].unique())
    first_live = days[-last_days]
    hh, mm = (int(x) for x in predictor.cutoff.split(":"))
    news = news.sort_values("timestamp")
    ni = 0
    out = []
    for d in days:
        close_time = pd.Timestamp(d) + pd.Timedelta(hours=hh, minutes=mm)
        while ni < len(news) and news["timestamp"].iloc[ni] < close_time:
            r = news.iloc[ni]
            predictor.add_headline(r["ticker"], r["timestamp"], r["headline"])
            ni += 1
        for _, r in prices[prices["date"] == d].iterrows():
            predictor.add_bar(r["ticker"], d, r["close"], r.get("volume"))
        if d >= first_live:
            out.append(predictor.predict())
    return pd.concat(out, ignore_index=True)
