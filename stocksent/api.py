"""HTTP wrapper around OnlinePredictor (needs `fastapi` and `uvicorn`).

    POST /bars       {"ticker": "AAPL", "date": "2024-03-01", "close": 179.66, "volume": 73488000}
    POST /news       {"ticker": "AAPL", "timestamp": "2024-03-01T09:12:00", "headline": "..."}
    GET  /predict    forecasts for every ticker with enough history
    GET  /predict/{ticker}
    GET  /health

State lives in memory. That's fine for a research demo; anything more serious
would put bars and headlines in a database and rebuild the buffer on start-up.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .stream import OnlinePredictor


class Bar(BaseModel):
    ticker: str
    date: str
    close: float
    volume: float | None = None


class Headline(BaseModel):
    ticker: str
    timestamp: str
    headline: str


def create_app(predictor: OnlinePredictor) -> FastAPI:
    app = FastAPI(title="stocksent", version="0.3.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "tickers": sorted(predictor.bars),
                "bars": {k: len(v) for k, v in predictor.bars.items()},
                "headlines_buffered": len(predictor.news)}

    @app.post("/bars")
    def add_bar(bar: Bar):
        try:
            predictor.add_bar(bar.ticker, bar.date, bar.close, bar.volume)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        return {"ok": True}

    @app.post("/news")
    def add_news(h: Headline):
        return {"ok": True, "score": predictor.add_headline(h.ticker, h.timestamp, h.headline)}

    def _predict(ticker=None):
        if ticker is not None and ticker not in predictor.bars:
            raise HTTPException(404, f"no bars for {ticker}")
        if not predictor.bars or min(len(v) for v in predictor.bars.values()) < 25:
            raise HTTPException(425, "need at least 25 bars per ticker before forecasting")
        df = predictor.predict(ticker)
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        return df.to_dict("records")

    @app.get("/predict")
    def predict_all():
        return _predict()

    @app.get("/predict/{ticker}")
    def predict_one(ticker: str):
        return _predict(ticker)[0]

    return app
