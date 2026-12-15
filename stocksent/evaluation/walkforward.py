"""Expanding-window walk-forward evaluation.

Train on everything up to a date, predict the next `refit_every` trading days,
move forward, repeat. No shuffling, no k-fold: a random split on daily stock
data lets the model train on Wednesday and test on Tuesday, and the regime
information in the features is enough to make that look like skill.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..models import make_model, model_label


def splits(dates: pd.DatetimeIndex, min_train: int, step: int, embargo: int = 1):
    """Yield (train_dates, test_dates).

    `embargo` drops the last few training days. With a one-day-ahead target it
    isn't strictly needed (row t-1's target is known by the close of t), but it
    costs almost nothing and keeps things safe if someone switches to a
    multi-day target.
    """
    dates = pd.DatetimeIndex(sorted(dates))
    k = min_train
    while k < len(dates):
        yield dates[: max(1, k - embargo)], dates[k: k + step]
        k += step


def walk_forward(panel, specs: list[tuple[str, str]], min_train: int = 500, step: int = 63,
                 embargo: int = 1, model_kw: dict | None = None, verbose: bool = True) -> pd.DataFrame:
    """Run every (model, feature_set) spec through the same splits.

    Returns one row per (date, ticker) in the test periods, with the realised
    target and one forecast column per model.
    """
    model_kw = model_kw or {}
    df = panel.df
    date_pos = df.groupby("date").indices
    out = df[["date", "ticker", "target"]].copy()
    labels = [model_label(m, fs) for m, fs in specs]
    for lab in labels:
        out[lab] = np.nan
    first_test = None
    for (name, fs), lab in zip(specs, labels):
        t0 = time.time()
        model = None
        for train_d, test_d in splits(panel.dates, min_train, step, embargo):
            tr = np.concatenate([date_pos[d] for d in train_d])
            te = np.concatenate([date_pos[d] for d in test_d])
            model = make_model(name, fs, **model_kw.get(name, {}))
            model.fit(panel, tr)
            out.loc[te, lab] = model.predict(panel, te)
            if first_test is None:
                first_test = test_d[0]
        if verbose:
            print(f"  {lab:<22s} {time.time() - t0:6.1f}s")
    out = out[out["date"] >= first_test].dropna(subset=["target"])
    return out.reset_index(drop=True)
