"""Synthetic market with a planted news effect.

Why bother with a simulator when real data exists? Because on real data you
never know the right answer. Here I control exactly how much tomorrow's return
depends on today's news, so I can check whether the pipeline finds an effect
when there is one, ignores it when there isn't, and how many years of data it
takes to tell the two apart (see experiments/power.py).

Generating process, per ticker i and trading day t:

    s_t        latent "news state", AR(1) with unit variance
    sigma_t    GARCH(1,1) volatility
    r_{t+1}  = sigma_{t+1} * (b * s_t + sqrt(1 - b^2) * z_{t+1}) + market part

Headlines come in two kinds:
  * informative: published between the previous close and today's close, their
    tone depends on s_t, so they carry information about r_{t+1};
  * reactive: written *about* the day's price move ("X shares jump 3%"), timed
    from mid-session into the evening. They describe r_t, which is already in
    the price, but if you attach them to the wrong day they leak the target.

That second kind is the thing that makes a lot of public "news predicts
stocks" notebooks look far better than they are.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COMPANIES = {
    "NWD": "Northwind",
    "HLV": "Halvorsen",
    "KST": "Kestrel Systems",
    "ORB": "Orbis Foods",
    "TRN": "Tarn Energy",
    "VLX": "Valex Bio",
}

POS_EVENTS = [
    "{c} beats quarterly earnings estimates",
    "{c} raises full-year guidance",
    "{c} wins multi-year contract with federal agency",
    "{c} announces share buyback program",
    "analysts upgrade {c} to buy",
    "{c} reports record revenue as demand strengthens",
    "{c} secures regulatory approval for new product",
    "{c} expands margins on strong pricing",
    "{c} CEO says outlook remains strong",
    "{c} signs partnership to boost growth",
]
NEG_EVENTS = [
    "{c} misses quarterly earnings estimates",
    "{c} cuts full-year guidance",
    "{c} faces lawsuit over product defects",
    "{c} announces layoffs amid weak demand",
    "analysts downgrade {c} to sell",
    "{c} reports loss as costs rise",
    "regulators open probe into {c} accounting",
    "{c} warns of supply chain disruption",
    "{c} delays product launch after setbacks",
    "{c} sees no growth in core segment",
]
NEUTRAL_EVENTS = [
    "{c} to present at industry conference",
    "{c} names new board member",
    "{c} schedules annual shareholder meeting",
    "{c} files quarterly report",
    "what to watch from {c} this week",
]
UP_MOVES = ["shares of {c} jump {p}%", "{c} stock rallies {p}% in afternoon trade",
            "{c} climbs {p}% as investors cheer", "{c} shares surge {p}%"]
DOWN_MOVES = ["shares of {c} fall {p}%", "{c} stock slides {p}% in afternoon trade",
              "{c} drops {p}% as investors sell", "{c} shares plunge {p}%"]


@dataclass
class SimConfig:
    n_days: int = 2000
    tickers: tuple[str, ...] = ("NWD", "HLV", "KST", "ORB")
    start: str = "2016-01-04"
    effect: float = 0.08          # b above; 0 means news is useless
    sent_persistence: float = 0.7  # AR(1) coefficient of s_t
    news_per_day: float = 5.0     # mean informative headlines per ticker-day
    reactive_per_day: float = 1.5  # mean "shares jump x%" headlines per ticker-day
    tone_noise: float = 1.0       # how loosely headline tone follows s_t
    market_beta: float = 0.8
    seed: int = 0
    garch: tuple[float, float, float] = field(default=(0.05, 0.08, 0.90))  # omega-ish scale, alpha, beta


def _garch_path(rng, n, alpha, beta, daily_vol, df=5):
    """Student-t GARCH(1,1) innovations scaled to a target unconditional vol."""
    var_uncond = daily_vol ** 2
    omega = var_uncond * (1 - alpha - beta)
    sig2 = np.empty(n)
    eps = np.empty(n)
    sig2[0] = var_uncond
    t_scale = np.sqrt((df - 2) / df)
    for t in range(n):
        if t > 0:
            sig2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sig2[t - 1]
        eps[t] = np.sqrt(sig2[t]) * rng.standard_t(df) * t_scale
    return np.sqrt(sig2), eps


def _ar1(rng, n, phi):
    x = np.empty(n)
    x[0] = rng.standard_normal()
    scale = np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + scale * rng.standard_normal()
    return x


def simulate(cfg: SimConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (prices, news) data frames in the same format the real loaders produce."""
    rng = np.random.default_rng(cfg.seed)
    dates = pd.bdate_range(cfg.start, periods=cfg.n_days)
    n = len(dates)
    _, alpha, beta = cfg.garch

    _, mkt = _garch_path(rng, n, alpha, beta, daily_vol=0.009)

    price_rows, news_rows = [], []
    b = cfg.effect
    for tk in cfg.tickers:
        name = COMPANIES.get(tk, tk)
        s = _ar1(rng, n, cfg.sent_persistence)
        sig, _ = _garch_path(rng, n, alpha, beta, daily_vol=0.014)
        z = rng.standard_normal(n)
        idio = np.zeros(n)
        # r[t] is the return from close t-1 to close t; it loads on s[t-1]
        idio[1:] = sig[1:] * (b * s[:-1] + np.sqrt(1 - b ** 2) * z[1:])
        r = cfg.market_beta * mkt + idio
        r[0] = 0.0
        close = 50.0 * np.exp(np.cumsum(r))
        vol_base = rng.uniform(5e5, 3e6)
        volume = (vol_base * np.exp(0.3 * rng.standard_normal(n) + 8 * np.abs(r))).astype(int)
        price_rows.append(pd.DataFrame({"date": dates, "ticker": tk, "close": close, "volume": volume}))

        # pandas 3 defaults to microsecond indexes, so all epoch arithmetic below is pinned to ns.
        # informative headlines for day t land between close(t-1) and close(t).
        # Vectorised because the power study calls this a few hundred times.
        close_ns = (dates + pd.Timedelta(hours=16)).as_unit("ns").asi8
        prev_ns = np.r_[close_ns[0] - 86_400 * 10**9, close_ns[:-1]]
        n_info = rng.poisson(cfg.news_per_day, n)
        day = np.repeat(np.arange(n), n_info)
        tone = s[day] + cfg.tone_noise * rng.standard_normal(len(day))
        u = rng.uniform(0.001, 0.999, len(day))
        ts = prev_ns[day] + (u * (close_ns[day] - prev_ns[day])).astype(np.int64)
        pick = rng.integers(0, 10, len(day))
        for k in range(len(day)):
            if abs(tone[k]) < 0.35:
                text = NEUTRAL_EVENTS[pick[k] % len(NEUTRAL_EVENTS)]
            elif tone[k] > 0:
                text = POS_EVENTS[pick[k]]
            else:
                text = NEG_EVENTS[pick[k]]
            news_rows.append((ts[k], tk, text.format(c=name)))

        # reactive headlines describe r[t]; written from 13:00 to 21:00 on day t
        n_react = rng.poisson(cfg.reactive_per_day, n)
        n_react[0] = 0
        n_react[np.abs(r) <= 0.004] = 0
        day = np.repeat(np.arange(n), n_react)
        hrs = rng.uniform(13, 21, len(day))
        ts = dates.as_unit("ns").asi8[day] + (hrs * 3600e9).astype(np.int64)
        pick = rng.integers(0, 4, len(day))
        for k in range(len(day)):
            ret = r[day[k]]
            pool = UP_MOVES if ret > 0 else DOWN_MOVES
            news_rows.append((ts[k], tk, pool[pick[k]].format(c=name, p=f"{abs(ret) * 100:.1f}")))

    prices = pd.concat(price_rows, ignore_index=True)
    news = pd.DataFrame(news_rows, columns=["timestamp", "ticker", "headline"])
    news["timestamp"] = pd.to_datetime(news["timestamp"].astype("int64"), unit="ns")
    news = news.sort_values(["timestamp", "ticker"]).reset_index(drop=True)
    return prices, news
