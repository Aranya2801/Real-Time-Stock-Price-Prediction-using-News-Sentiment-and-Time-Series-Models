"""Command line entry point: python -m stocksent <command> ..."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def _cfg(args):
    from .pipeline import load_config
    cfg = load_config(args.config)
    if getattr(args, "out", None):
        cfg["output"]["dir"] = args.out
    return cfg


def cmd_simulate(args):
    from .data.synthetic import simulate
    from .pipeline import sim_config
    cfg = _cfg(args)
    prices, news = simulate(sim_config(cfg.get("synthetic", {})))
    out = Path(args.out or "data/synthetic")
    out.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out / "prices.csv", index=False)
    news.to_csv(out / "news.csv", index=False)
    print(f"wrote {len(prices):,} bars and {len(news):,} headlines to {out}")


def cmd_fetch(args):
    from .data.loaders import fetch_prices_yahoo
    df = fetch_prices_yahoo(args.tickers, args.start, args.end)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df):,} rows to {args.out}")


def cmd_score(args):
    from .pipeline import load_data, score_news
    cfg = _cfg(args)
    _, news = load_data(cfg)
    scored = score_news(news, cfg)
    scored.to_csv(args.save, index=False)
    print(scored["score"].describe().to_string())


def cmd_run(args):
    from .experiments import compare
    compare.run(_cfg(args))


def cmd_leakage(args):
    from .experiments import leakage
    leakage.run(_cfg(args))


def cmd_power(args):
    from .experiments import power
    power.run(args.out or "reports/power", n_seeds=args.seeds, workers=args.workers)


def cmd_train(args):
    from .models import make_model
    from .pipeline import load_data, make_panel, score_news
    cfg = _cfg(args)
    prices, news = load_data(cfg)
    panel = make_panel(prices, score_news(news, cfg), cfg)
    idx = np.flatnonzero(panel.df["target"].notna().to_numpy())
    model = make_model(args.model, args.features).fit(panel, idx)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    with open(args.save, "wb") as f:
        pickle.dump({"model": model, "feature_set": args.features, "name": args.model,
                     "sentiment": cfg["sentiment"], "trained_until": str(panel.df["date"].max().date())}, f)
    print(f"saved {args.model}[{args.features}] trained on {len(idx):,} rows -> {args.save}")


def cmd_replay(args):
    from .models import make_model
    from .pipeline import load_data, make_panel, score_news
    from .stream import OnlinePredictor, replay
    cfg = _cfg(args)
    prices, news = load_data(cfg)
    scored = score_news(news, cfg)
    panel = make_panel(prices, scored, cfg)
    days = sorted(panel.df["date"].unique())
    cut = days[-args.days]
    train_idx = np.flatnonzero((panel.df["date"] < cut).to_numpy() & panel.df["target"].notna().to_numpy())
    model = make_model(args.model, args.features).fit(panel, train_idx)
    s = cfg["sentiment"]
    live = replay(prices, news, OnlinePredictor(model, args.features, s["scorer"], s["cutoff"], s["halflife"]),
                  last_days=args.days)
    test_idx = np.flatnonzero((panel.df["date"] >= cut).to_numpy())
    batch = panel.df.loc[test_idx, ["date", "ticker", "target"]].assign(batch=model.predict(panel, test_idx))
    m = live.merge(batch, on=["date", "ticker"])
    diff = (m["forecast"] - m["batch"]).abs()
    print(f"{len(m)} forecasts compared; max |online - batch| = {diff.max():.2e}")
    hit = (np.sign(m["forecast"]) == np.sign(m["target"]))[m["target"].notna()].mean()
    print(f"hit rate over the replay window: {100 * hit:.1f}%")
    if args.save:
        m.to_csv(args.save, index=False)


def cmd_serve(args):
    import uvicorn

    from .api import create_app
    from .stream import OnlinePredictor
    uvicorn.run(create_app(OnlinePredictor.load(args.model)), host=args.host, port=args.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="stocksent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--config", "-c", default=None, help="TOML config (see configs/)")
        sp.add_argument("--out", default=None, help="output directory")
        sp.set_defaults(fn=fn)
        return sp

    add("simulate", cmd_simulate, "write a synthetic market (prices.csv, news.csv)")
    sp = sub.add_parser("fetch-prices", help="download daily prices from Yahoo Finance")
    sp.add_argument("tickers", nargs="+")
    sp.add_argument("--start", default="2015-01-01")
    sp.add_argument("--end", default=None)
    sp.add_argument("--out", default="data/real/prices.csv")
    sp.set_defaults(fn=cmd_fetch)
    sp = add("score", cmd_score, "score headlines and save them")
    sp.add_argument("--save", default="scored_news.csv")
    add("run", cmd_run, "walk-forward comparison of all models")
    add("leakage", cmd_leakage, "correct vs same-day headline alignment")
    sp = add("power", cmd_power, "simulation study: how much data to detect an effect")
    sp.add_argument("--seeds", type=int, default=30)
    sp.add_argument("--workers", type=int, default=2)
    for name, fn, h in [("train", cmd_train, "fit one model on all data and pickle it"),
                        ("replay", cmd_replay, "stream history through the online predictor")]:
        sp = add(name, fn, h)
        sp.add_argument("--model", default="ridge")
        sp.add_argument("--features", default="price+sent")
        if name == "train":
            sp.add_argument("--save", default="models/model.pkl")
        else:
            sp.add_argument("--days", type=int, default=60)
            sp.add_argument("--save", default=None)
    sp = sub.add_parser("serve", help="run the HTTP API with a trained model")
    sp.add_argument("--model", default="models/model.pkl")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
