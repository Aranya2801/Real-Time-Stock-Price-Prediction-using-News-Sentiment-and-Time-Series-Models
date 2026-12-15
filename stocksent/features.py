"""Price features, the prediction target and the joined panel.

Kept short on purpose. Throwing 200 technical indicators at daily returns
mostly buys you overfitting; the handful here covers the usual suspects
(short-term reversal, momentum, volatility, volume) and every one of them only
uses data up to and including day t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sentiment.align import SENT_FEATURES

PRICE_FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_21",
    "vol_5", "vol_21", "vol_ratio",
    "rsi_14", "dist_ma_20", "volume_z", "mkt_ret_1",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0) / 100 - 0.5  # centred, roughly [-0.5, 0.5]


def price_features(prices: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for tk, g in prices.groupby("ticker", sort=False):
        g = g.sort_values("date").set_index("date")
        c = g["close"]
        r = np.log(c).diff()
        f = pd.DataFrame(index=g.index)
        f["ret_1"] = r
        f["ret_2"] = r.rolling(2).sum()
        f["ret_3"] = r.rolling(3).sum()
        f["ret_5"] = r.rolling(5).sum()
        f["ret_21"] = r.rolling(21).sum()
        f["vol_5"] = r.rolling(5).std()
        f["vol_21"] = r.rolling(21).std()
        f["vol_ratio"] = f["vol_5"] / f["vol_21"] - 1
        f["rsi_14"] = _rsi(c)
        f["dist_ma_20"] = c / c.rolling(20).mean() - 1
        if "volume" in g:
            lv = np.log1p(g["volume"].astype(float))
            f["volume_z"] = (lv - lv.rolling(21).mean()) / lv.rolling(21).std()
        else:
            f["volume_z"] = 0.0
        # target: next-day log return. The last row has no target.
        f["target"] = r.shift(-1)
        f["ticker"] = tk
        frames.append(f.reset_index())
    out = pd.concat(frames, ignore_index=True)
    # equal-weight "market" return from all tickers in the file, lagged like the rest
    mkt = out.groupby("date")["ret_1"].mean().rename("mkt_ret_1")
    out = out.merge(mkt, left_on="date", right_index=True, how="left")
    return out


@dataclass
class Panel:
    df: pd.DataFrame            # one row per (date, ticker), sorted by date then ticker
    price_cols: list[str]
    sent_cols: list[str]

    def cols(self, feature_set: str) -> list[str]:
        if feature_set == "price":
            return self.price_cols
        if feature_set == "sent":
            return self.sent_cols
        if feature_set == "price+sent":
            return self.price_cols + self.sent_cols
        raise ValueError(feature_set)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.df["date"].unique())


def build_panel(prices: pd.DataFrame, sent: pd.DataFrame | None, warmup: int = 21) -> Panel:
    pf = price_features(prices)
    if sent is not None:
        pf = pf.merge(sent, on=["date", "ticker"], how="left")
        sent_cols = SENT_FEATURES
        pf[sent_cols] = pf[sent_cols].fillna(0.0)
    else:
        sent_cols = []
    # drop the warm-up rows where rolling windows are incomplete
    pf["_k"] = pf.groupby("ticker").cumcount()
    pf = pf[pf["_k"] >= warmup].drop(columns="_k")
    pf = pf.replace([np.inf, -np.inf], np.nan)
    pf[PRICE_FEATURES] = pf[PRICE_FEATURES].fillna(0.0)
    pf = pf.sort_values(["date", "ticker"]).reset_index(drop=True)
    return Panel(pf, list(PRICE_FEATURES), list(sent_cols))
