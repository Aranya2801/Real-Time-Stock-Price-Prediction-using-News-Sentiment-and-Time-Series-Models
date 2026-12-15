"""Turning scored headlines into daily features without peeking at the future.

The row for (ticker, day t) is what you know at the close of day t, and its
target is the return from close t to close t+1. So a headline can feed row t
only if it was published before close t.

Two ways to assign headlines to rows are implemented:

  "cutoff"     a headline belongs to the first session whose close (16:00 ET
               by default) comes after its timestamp. A 17:30 headline on
               Monday feeds Tuesday's row. This is the correct one.

  "calendar"   a headline belongs to its calendar date, and that date's news is
               used to predict that date's return. This is what the popular
               Kaggle DJIA-news setup does (headlines of day d -> label of day
               d). It leaks: anything written during or after day d's session,
               including "stock X falls 3%", is used to predict day d.

"calendar" exists only so the leakage experiment can measure the damage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALIGN_MODES = ("cutoff", "calendar")


def assign_sessions(news: pd.DataFrame, trading_days: pd.DatetimeIndex, mode: str = "cutoff",
                    cutoff: str = "16:00") -> pd.Series:
    """Return, for each headline, the trading day whose row it is allowed to feed.

    NaT means the headline falls outside the price history.
    """
    if mode not in ALIGN_MODES:
        raise ValueError(f"mode must be one of {ALIGN_MODES}")
    days = pd.DatetimeIndex(trading_days).sort_values().unique()
    ts = news["timestamp"].to_numpy(dtype="datetime64[ns]")
    if mode == "cutoff":
        hh, mm = (int(x) for x in cutoff.split(":"))
        closes = (days + pd.Timedelta(hours=hh, minutes=mm)).to_numpy()
        pos = np.searchsorted(closes, ts, side="right")
        # side="right": a headline stamped exactly at the close counts as after it
    else:
        dates = news["timestamp"].dt.normalize().to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(days.to_numpy(), dates, side="left")
        pos = pos - 1  # day d's headlines go on the row of d-1, whose target is r_d
        pos[pos < 0] = len(days)  # nothing before the first day to attach to
    out = np.full(len(ts), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = pos < len(days)
    out[ok] = days.to_numpy()[pos[ok]]
    return pd.Series(out, index=news.index, name="session")


def daily_sentiment(scored: pd.DataFrame, prices: pd.DataFrame, mode: str = "cutoff",
                    cutoff: str = "16:00", halflife: float = 3.0) -> pd.DataFrame:
    """Aggregate headline scores into one row per (ticker, trading day).

    `scored` needs timestamp, ticker, score. Days without news get zeros for the
    daily stats; the decayed average carries the last known tone forward.
    """
    out = []
    for tk, px in prices.groupby("ticker", sort=False):
        days = pd.DatetimeIndex(px["date"].sort_values().unique())
        frame = pd.DataFrame(index=days)
        nw = scored[scored["ticker"] == tk]
        if len(nw):
            sess = assign_sessions(nw, days, mode, cutoff)
            nw = nw.assign(session=sess.values).dropna(subset=["session"])
            g = nw.groupby("session")["score"]
            frame["n"] = g.size()
            frame["sum"] = g.sum()
            frame["pos"] = nw[nw["score"] > 0.05].groupby("session").size()
            frame["neg"] = nw[nw["score"] < -0.05].groupby("session").size()
        frame = frame.reindex(columns=["n", "sum", "pos", "neg"]).fillna(0.0)

        n, s = frame["n"], frame["sum"]
        feats = pd.DataFrame(index=days)
        feats["sent_mean"] = np.where(n > 0, s / n.clip(lower=1), 0.0)
        feats["sent_net"] = (frame["pos"] - frame["neg"]) / (n + 1.0)
        feats["sent_log_n"] = np.log1p(n)
        # count-weighted decayed average: old tone fades unless refreshed
        ew_s = s.ewm(halflife=halflife, adjust=True).mean()
        ew_n = n.ewm(halflife=halflife, adjust=True).mean()
        feats["sent_ewm"] = np.where(ew_n > 1e-9, ew_s / ew_n.where(ew_n > 1e-9, 1.0), 0.0)
        prev = feats["sent_ewm"].shift(1).fillna(0.0)
        feats["sent_shock"] = np.where(n > 0, feats["sent_mean"] - prev, 0.0)
        typical = feats["sent_log_n"].rolling(20, min_periods=5).mean()
        feats["news_volume_z"] = (feats["sent_log_n"] - typical).fillna(0.0)
        feats["ticker"] = tk
        out.append(feats.rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True)


SENT_FEATURES = ["sent_mean", "sent_net", "sent_log_n", "sent_ewm", "sent_shock", "news_volume_z"]
