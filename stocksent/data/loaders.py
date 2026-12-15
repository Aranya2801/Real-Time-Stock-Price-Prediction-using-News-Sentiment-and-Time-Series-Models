"""Loading prices and headlines from disk (or Yahoo Finance for prices).

Everything downstream works on two long-format tables:

    prices: date, ticker, close[, volume]       one row per ticker per trading day
    news:   timestamp, ticker, headline          one row per headline

Timestamps are treated as US/Eastern wall-clock time. If the file has
timezone-aware timestamps they get converted; naive ones are assumed to be
Eastern already. A lot of free news datasets only have a date and no time,
which makes a big difference for alignment -- see sentiment/align.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MARKET_TZ = "America/New_York"


def load_prices(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "adj close" in df.columns:
        df = df.rename(columns={"adj close": "adj_close"})
    if "adj_close" in df.columns:
        # use adjusted prices so splits and dividends don't show up as crashes
        df["close"] = df["adj_close"]
    missing = {"date", "ticker", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    keep = [c for c in ("date", "ticker", "close", "volume") if c in df.columns]
    df = df[keep].dropna(subset=["close"])
    df = df.drop_duplicates(["ticker", "date"], keep="last")
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_news(path: str | Path, columns: dict[str, str] | None = None,
              date_only_time: str = "12:00") -> pd.DataFrame:
    """Read a headline file.

    `columns` maps our names to the file's names, e.g. for FNSPID:
        {"timestamp": "Date", "ticker": "Stock_symbol", "headline": "Article_title"}

    If the timestamps have no time-of-day component, `date_only_time` is used.
    Noon is a deliberately pessimistic choice: it puts the headline *before*
    that day's close, so it can only be used to predict the next day. Picking
    00:00 would be the same thing; picking 23:59 would be the leaky choice.
    """
    df = pd.read_csv(path)
    if columns:
        df = df.rename(columns={v: k for k, v in columns.items()})
    missing = {"timestamp", "ticker", "headline"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)} (pass a column map)")
    df = df[["timestamp", "ticker", "headline"]].dropna()
    raw = df["timestamp"].astype(str)
    ts = pd.to_datetime(raw, utc=raw.str.contains(r"[+-]\d\d:?\d\d$|Z$|UTC", regex=True).any(),
                        format="mixed")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(MARKET_TZ).dt.tz_localize(None)
    date_only = (ts == ts.dt.normalize()).all()
    if date_only:
        hh, mm = (int(x) for x in date_only_time.split(":"))
        ts = ts + pd.Timedelta(hours=hh, minutes=mm)
    df["timestamp"] = ts
    df["headline"] = df["headline"].astype(str).str.strip()
    df = df[df["headline"].str.len() > 0]
    df = df.drop_duplicates(["ticker", "headline", "timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_prices_yahoo(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily bars with yfinance (optional dependency)."""
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover
        raise SystemExit("pip install yfinance to download prices") from e
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False,
                      group_by="ticker")
    frames = []
    for tk in tickers:
        sub = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
        sub = sub.rename(columns=str.lower).reset_index().rename(columns={"Date": "date"})
        sub["ticker"] = tk
        frames.append(sub[["date", "ticker", "close", "volume"]])
    out = pd.concat(frames, ignore_index=True).dropna(subset=["close"])
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    return out
