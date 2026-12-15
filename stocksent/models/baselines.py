from __future__ import annotations

import warnings

import numpy as np


class ZeroModel:
    """Random-walk forecast: tomorrow's expected log return is zero.

    For daily stock returns this is the benchmark to beat. A
    model that can't beat it in squared error isn't forecasting anything.
    """
    name = "zero"

    def fit(self, panel, idx):
        return self

    def predict(self, panel, idx):
        return np.zeros(len(idx))


class MeanModel:
    """Historical mean of the training targets (pooled over tickers)."""
    name = "mean"

    def fit(self, panel, idx):
        y = panel.df["target"].iloc[idx].dropna()
        self.mu = float(y.mean()) if len(y) else 0.0
        return self

    def predict(self, panel, idx):
        return np.full(len(idx), self.mu)


class ARIMAModel:
    """ARIMA(p,0,q) per ticker on daily returns.

    Parameters are estimated on the training window only. For the test rows the
    fitted parameters are applied to the full return series, so each forecast
    uses returns up to day t and nothing later (that's what one-step-ahead
    fitted values of a state-space model are).
    """
    name = "arima"

    def __init__(self, order=(1, 0, 1)):
        self.order = tuple(order)
        self.params = {}

    def fit(self, panel, idx):
        from statsmodels.tsa.arima.model import ARIMA

        df = panel.df.iloc[idx]
        self.params = {}
        for tk, g in df.groupby("ticker"):
            y = g["target"].dropna().to_numpy() * 100  # percent units keep the optimizer happy
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(y, order=self.order, trend="c").fit()
            self.params[tk] = res.params
        return self

    def predict(self, panel, idx):
        from statsmodels.tsa.arima.model import ARIMA

        df = panel.df
        rows = df.iloc[idx]
        out = np.zeros(len(idx))
        last = int(np.max(idx))
        for tk in rows["ticker"].unique():
            if tk not in self.params:
                continue
            hist = df.iloc[: last + 1]
            hist = hist[hist["ticker"] == tk]
            y = hist["target"].to_numpy() * 100
            # The test targets are in y, which looks wrong but isn't: the
            # one-step prediction for row j only uses y[:j]. That is exactly
            # "returns up to day t" because y[j-1] is the return of day t.
            # tests/test_no_lookahead.py checks this by scrambling the future.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = ARIMA(y, order=self.order, trend="c")
                res = mod.filter(self.params[tk])
            pred = res.predict()  # one-step-ahead, pred[j] = E[y_j | y_<j]
            pos = {i: k for k, i in enumerate(hist.index)}
            mask = rows["ticker"].to_numpy() == tk
            out[mask] = np.array([pred[pos[i]] for i in rows.index[mask]]) / 100
        return out
