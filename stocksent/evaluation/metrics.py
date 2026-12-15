"""Forecast accuracy metrics and the tests that say whether a difference is real.

With a panel of several stocks, errors on the same day are strongly correlated
(they share the market move). Treating every (stock, day) as independent
overstates the evidence by roughly the number of stocks. So the tests below
average losses across stocks first and run on the resulting daily series,
with a Newey-West variance for whatever autocorrelation is left.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_var(x: np.ndarray, lags: int | None = None) -> float:
    """HAC long-run variance of a series (Bartlett kernel)."""
    x = np.asarray(x, float) - np.mean(x)
    T = len(x)
    if lags is None:
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))
    v = x @ x / T
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (x[k:] @ x[:-k]) / T
    return float(v)


def _hac_tstat(d: np.ndarray) -> tuple[float, int]:
    T = len(d)
    v = newey_west_var(d)
    return float(np.mean(d) / np.sqrt(v / T)) if v > 0 else 0.0, T


def diebold_mariano(y, p_bench, p_model, dates) -> dict:
    """DM test of equal squared-error loss, one-sided: is the model better?

    Uses the Harvey-Leybourne-Newbold small-sample version with h = 1.
    Fine for non-nested comparisons. For "the same model plus sentiment" use
    clark_west instead, because DM is undersized when models are nested.
    """
    d = (np.asarray(y) - p_bench) ** 2 - (np.asarray(y) - p_model) ** 2
    d = pd.Series(d).groupby(np.asarray(dates)).mean().to_numpy()
    t, T = _hac_tstat(d)
    t *= np.sqrt((T - 1) / T)  # HLN correction for h=1
    return {"stat": t, "p": float(stats.t.sf(t, T - 1))}


def clark_west(y, p_small, p_big, dates) -> dict:
    """Clark & West (2007) test for nested models, one-sided.

    H0: the bigger model (e.g. price + sentiment) adds nothing over the smaller
    one (price only). The adjustment term corrects for the noise the extra
    parameters add to the bigger model's forecasts under the null.
    """
    y = np.asarray(y)
    f = (y - p_small) ** 2 - ((y - p_big) ** 2 - (p_small - p_big) ** 2)
    f = pd.Series(f).groupby(np.asarray(dates)).mean().to_numpy()
    t, T = _hac_tstat(f)
    return {"stat": t, "p": float(stats.norm.sf(t))}


def pesaran_timmermann(y, p) -> dict:
    """Pesaran-Timmermann (1992) test of directional accuracy.

    Checks whether sign(p) predicts sign(y) better than two independent coin
    flips with the same marginal frequencies would. A 53% hit rate can be
    nothing at all if the stock went up 53% of the time and the model always
    says "up".
    """
    y, p = np.asarray(y), np.asarray(p)
    keep = (y != 0) & (p != 0)
    y, p = y[keep] > 0, p[keep] > 0
    n = len(y)
    if n < 10:
        return {"stat": np.nan, "p": np.nan}
    py, pp = y.mean(), p.mean()
    hit = (y == p).mean()
    p_star = py * pp + (1 - py) * (1 - pp)
    v_hit = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * pp * (1 - pp) + (2 * pp - 1) ** 2 * py * (1 - py)) / n \
        + 4 * py * pp * (1 - py) * (1 - pp) / n ** 2
    denom = v_hit - v_star
    if denom <= 0 or pp in (0, 1):
        return {"stat": np.nan, "p": np.nan}
    s = (hit - p_star) / np.sqrt(denom)
    return {"stat": float(s), "p": float(stats.norm.sf(s))}


def forecast_table(preds: pd.DataFrame, models: list[str], bench: str = "zero") -> pd.DataFrame:
    y = preds["target"].to_numpy()
    dates = preds["date"].to_numpy()
    pb = preds[bench].to_numpy() if bench in preds else np.zeros(len(y))
    sse_b = np.sum((y - pb) ** 2)
    rows = []
    for m in models:
        p = preds[m].to_numpy()
        e = y - p
        hit = np.mean(np.sign(p[p != 0]) == np.sign(y[p != 0])) if np.any(p != 0) else np.nan
        dm = diebold_mariano(y, pb, p, dates) if m != bench else {"stat": np.nan, "p": np.nan}
        pt = pesaran_timmermann(y, p)
        rows.append({
            "model": m,
            "rmse_bp": 1e4 * np.sqrt(np.mean(e ** 2)),
            "mae_bp": 1e4 * np.mean(np.abs(e)),
            "r2_oos_pct": 100 * (1 - np.sum(e ** 2) / sse_b),
            "hit_rate_pct": 100 * hit,
            "dm_p": dm["p"],
            "pt_p": pt["p"],
        })
    return pd.DataFrame(rows).set_index("model")


def sentiment_gain_table(preds: pd.DataFrame, bases=("ridge", "hgb", "lstm")) -> pd.DataFrame:
    """For each model family, does adding sentiment beat the price-only version?"""
    y = preds["target"].to_numpy()
    dates = preds["date"].to_numpy()
    rows = []
    for b in bases:
        small, big = f"{b}[price]", f"{b}[price+sent]"
        if small not in preds or big not in preds:
            continue
        ps, pb = preds[small].to_numpy(), preds[big].to_numpy()
        cw = clark_west(y, ps, pb, dates)
        mse_s, mse_b = np.mean((y - ps) ** 2), np.mean((y - pb) ** 2)
        rows.append({"family": b, "mse_reduction_pct": 100 * (1 - mse_b / mse_s),
                     "cw_stat": cw["stat"], "cw_p": cw["p"]})
    return pd.DataFrame(rows).set_index("family") if rows else pd.DataFrame()
