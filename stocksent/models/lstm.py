"""Small LSTM over the last `lookback` days of features.

Pooled across tickers, so it sees N_tickers times more sequences than a
per-ticker model would. It's intentionally small (one layer, 32 units). With
daily returns, signal-to-noise is so low that bigger networks fit the noise
first. Early stopping on the last 10% of each training window does most of the
regularising.
"""
from __future__ import annotations

import weakref

import numpy as np
import torch
from torch import nn

from .tabular import clip_target


class _Net(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h[:, -1])).squeeze(-1)


def make_windows(panel, cols, lookback):
    """(n_rows, lookback, n_features) array; row i's window ends at row i itself.

    Built per ticker so a window never mixes two stocks. Early rows are
    zero-padded on the left.
    """
    df = panel.df
    X = df[cols].to_numpy(dtype=np.float32)
    W = np.zeros((len(df), lookback, len(cols)), dtype=np.float32)
    for _, rows in df.groupby("ticker").indices.items():
        rows = np.sort(rows)  # panel is date-sorted, so this is time order
        Xt = X[rows]
        for k in range(lookback):
            # slot lookback-1-k holds the value k steps back
            src = np.arange(len(rows)) - k
            ok = src >= 0
            W[rows[ok], lookback - 1 - k] = Xt[src[ok]]
    return W


class LSTMModel:
    def __init__(self, feature_set="price", lookback=20, hidden=32, dropout=0.2,
                 epochs=15, lr=1e-3, batch_size=256, patience=3, seed=0):
        self.feature_set = feature_set
        self.lookback = lookback
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self._panel_ref = None

    def _windows(self, panel):
        # windows are rebuilt only when a different panel object comes in
        if self._panel_ref is None or self._panel_ref() is not panel:
            self._W = make_windows(panel, panel.cols(self.feature_set), self.lookback)
            self._panel_ref = weakref.ref(panel)
        return self._W

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_W", None)
        state["_panel_ref"] = None
        return state

    def fit(self, panel, idx):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        W = self._windows(panel)
        y_all = panel.df["target"].to_numpy(dtype=np.float32)
        idx = np.asarray(idx)
        idx = idx[~np.isnan(y_all[idx])]

        flat = W[idx, -1]
        self.mu = flat.mean(0)
        self.sd = flat.std(0) + 1e-6
        y = clip_target(y_all[idx])
        self.y_sd = float(y.std()) or 1.0

        # last 10% of the training window (in time) is used for early stopping
        n_val = max(1, int(0.1 * len(idx)))
        tr, va = idx[:-n_val], idx[-n_val:]
        y_tr, y_va = y[:-n_val] / self.y_sd, y[-n_val:] / self.y_sd
        Xtr = torch.from_numpy((W[tr] - self.mu) / self.sd)
        Xva = torch.from_numpy((W[va] - self.mu) / self.sd)
        ytr, yva = torch.from_numpy(y_tr), torch.from_numpy(y_va)

        net = _Net(W.shape[2], self.hidden, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.HuberLoss(delta=1.0)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            perm = rng.permutation(len(tr))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(Xtr[b]), ytr[b])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(Xva), yva).item()
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict(self, panel, idx):
        W = self._windows(panel)
        X = torch.from_numpy((W[np.asarray(idx)] - self.mu) / self.sd)
        with torch.no_grad():
            return self.net(X).numpy().astype(float) * self.y_sd
