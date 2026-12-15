"""Forecasting models.

Every model has the same two methods:

    fit(panel, idx)      train on panel.df.iloc[idx]
    predict(panel, idx)  return next-day log-return forecasts for those rows

They get the whole panel rather than an X matrix because the univariate and
sequence models need each ticker's history, not just the current row. None of
them may look at panel.df["target"] outside of `idx` during fit.
"""
from __future__ import annotations

from .baselines import ARIMAModel, MeanModel, ZeroModel
from .tabular import TabularModel

UNIVARIATE = ("zero", "mean", "arima")
MULTIVARIATE = ("ridge", "hgb", "lstm")


def make_model(name: str, feature_set: str = "price", **kw):
    if name == "zero":
        return ZeroModel()
    if name == "mean":
        return MeanModel()
    if name == "arima":
        return ARIMAModel(**kw)
    if name in ("ridge", "hgb"):
        return TabularModel(name, feature_set, **kw)
    if name == "lstm":
        from .lstm import LSTMModel  # torch is optional
        return LSTMModel(feature_set, **kw)
    raise ValueError(f"unknown model {name!r}")


def model_label(name: str, feature_set: str) -> str:
    return name if name in UNIVARIATE else f"{name}[{feature_set}]"
