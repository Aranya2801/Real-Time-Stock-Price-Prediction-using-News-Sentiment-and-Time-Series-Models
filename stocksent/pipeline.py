"""Config -> data -> scored headlines -> panel."""
from __future__ import annotations

import tomllib
from dataclasses import fields
from pathlib import Path

import pandas as pd

from .data.loaders import load_news, load_prices
from .data.synthetic import SimConfig, simulate
from .features import Panel, build_panel
from .sentiment.align import daily_sentiment
from .sentiment.finbert import get_scorer

DEFAULTS = {
    "data": {"source": "synthetic"},
    "synthetic": {},
    "sentiment": {"scorer": "lexicon", "align": "cutoff", "cutoff": "16:00", "halflife": 3.0},
    "eval": {"min_train": 500, "step": 63, "embargo": 1, "cost_bps": 5.0,
             "models": ["zero", "mean", "arima", "ridge", "hgb", "lstm"],
             "feature_sets": ["price", "price+sent"],
             "extra_specs": [["ridge", "sent"]]},
    "output": {"dir": "reports/run"},
}


def load_config(path: str | Path | None) -> dict:
    cfg = {k: dict(v) for k, v in DEFAULTS.items()}
    if path:
        with open(path, "rb") as f:
            user = tomllib.load(f)
        for k, v in user.items():
            cfg.setdefault(k, {}).update(v)
    return cfg


def sim_config(d: dict) -> SimConfig:
    names = {f.name for f in fields(SimConfig)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown [synthetic] keys: {sorted(unknown)}")
    d = dict(d)
    if "tickers" in d:
        d["tickers"] = tuple(d["tickers"])
    return SimConfig(**d)


def load_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = cfg["data"]
    if d.get("source", "synthetic") == "synthetic":
        return simulate(sim_config(cfg.get("synthetic", {})))
    prices = load_prices(d["prices"])
    news = load_news(d["news"], columns=d.get("columns"), date_only_time=d.get("date_only_time", "12:00"))
    news = news[news["ticker"].isin(prices["ticker"].unique())]
    return prices, news


def score_news(news: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["sentiment"]
    kw = {k: v for k, v in s.items() if k in ("model_name", "cache", "batch_size", "device")}
    scorer = get_scorer(s["scorer"], **kw) if s["scorer"] == "finbert" else get_scorer(s["scorer"])
    return news.assign(score=scorer.score(news["headline"]))


def make_panel(prices, scored, cfg: dict, align: str | None = None) -> Panel:
    s = cfg["sentiment"]
    sent = daily_sentiment(scored, prices, mode=align or s["align"], cutoff=s["cutoff"],
                           halflife=s["halflife"])
    return build_panel(prices, sent)


def model_specs(cfg: dict) -> list[tuple[str, str]]:
    specs = []
    for m in cfg["eval"]["models"]:
        if m in ("zero", "mean", "arima"):
            specs.append((m, "price"))
        else:
            specs.extend((m, fs) for fs in cfg["eval"]["feature_sets"])
    specs.extend(tuple(x) for x in cfg["eval"].get("extra_specs", []))
    return specs
