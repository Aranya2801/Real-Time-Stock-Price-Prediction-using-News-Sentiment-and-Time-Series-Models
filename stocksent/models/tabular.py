from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def clip_target(y: np.ndarray, k: float = 5.0) -> np.ndarray:
    """Winsorise training targets at k standard deviations.

    A handful of crash days otherwise dominate a squared-error fit. Only ever
    applied to training targets, never to what we evaluate against.
    """
    s = np.nanstd(y)
    return np.clip(y, -k * s, k * s) if s > 0 else y


class TabularModel:
    """Pooled cross-sectional model on the current row's features."""

    def __init__(self, kind: str, feature_set: str = "price", seed: int = 0):
        self.kind = kind
        self.feature_set = feature_set
        self.seed = seed

    def _make(self):
        if self.kind == "ridge":
            return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 16)))
        if self.kind == "hgb":
            # shallow and heavily regularised; deeper trees just memorise noise here
            return HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.03, max_depth=3, min_samples_leaf=200,
                l2_regularization=1.0, random_state=self.seed)
        raise ValueError(self.kind)

    def fit(self, panel, idx):
        cols = panel.cols(self.feature_set)
        d = panel.df.iloc[idx].dropna(subset=["target"])
        self.cols = cols
        self.model = self._make().fit(d[cols].to_numpy(), clip_target(d["target"].to_numpy()))
        return self

    def predict(self, panel, idx):
        return self.model.predict(panel.df.iloc[idx][self.cols].to_numpy())

    def coefficients(self):
        """Standardised ridge coefficients, for the write-up."""
        if self.kind != "ridge":
            return None
        return dict(zip(self.cols, self.model[-1].coef_))
