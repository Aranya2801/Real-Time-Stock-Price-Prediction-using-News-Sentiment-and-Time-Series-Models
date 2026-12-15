"""A small finance word list with negation handling.

This is the fast, dependency-free scorer. It is obviously weaker than FinBERT
on real headlines, but it runs on 100k headlines in a couple of seconds, which
is what the simulation experiments need. The word list is my own and is tuned
for headline language (verbs like "jump", "slide", "beat", "miss"), not for
10-K filings -- for those the Loughran-McDonald dictionary is the standard
choice.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

POSITIVE = {
    # earnings / guidance
    "beat": 1.5, "beats": 1.5, "tops": 1.2, "exceeds": 1.2, "raise": 1.0, "raises": 1.2,
    "raised": 1.0, "record": 1.0, "strong": 1.0, "stronger": 1.0, "strengthens": 1.0,
    "growth": 0.8, "grows": 0.8, "profit": 0.8, "profitable": 1.0, "boost": 1.0,
    "boosts": 1.0, "expands": 0.8, "expansion": 0.6, "upbeat": 1.2, "optimistic": 1.0,
    # analyst actions
    "upgrade": 1.5, "upgrades": 1.5, "upgraded": 1.5, "buy": 0.6, "outperform": 1.2,
    "overweight": 0.8,
    # deals and approvals
    "wins": 1.0, "win": 0.8, "secures": 1.0, "approval": 1.0, "approves": 1.0,
    "approved": 1.0, "partnership": 0.5, "buyback": 1.0, "dividend": 0.5,
    # price moves
    "jump": 1.2, "jumps": 1.2, "surge": 1.5, "surges": 1.5, "rally": 1.2, "rallies": 1.2,
    "climb": 1.0, "climbs": 1.0, "gain": 1.0, "gains": 1.0, "soar": 1.5, "soars": 1.5,
    "rise": 0.8, "rises": 0.8, "cheer": 0.8, "rebound": 0.8,
}

NEGATIVE = {
    "miss": 1.5, "misses": 1.5, "missed": 1.5, "cut": 1.0, "cuts": 1.2, "loss": 1.2,
    "losses": 1.2, "weak": 1.0, "weaker": 1.0, "decline": 1.0, "declines": 1.0,
    "downgrade": 1.5, "downgrades": 1.5, "downgraded": 1.5, "sell": 0.6,
    "underperform": 1.2, "underweight": 0.8,
    "lawsuit": 1.2, "sued": 1.2, "probe": 1.2, "investigation": 1.2, "fraud": 2.0,
    "recall": 1.2, "layoffs": 1.2, "warns": 1.2, "warning": 1.0, "delay": 1.0,
    "delays": 1.0, "setback": 1.0, "setbacks": 1.0, "disruption": 1.0, "defects": 1.0,
    "bankruptcy": 2.0, "default": 1.5, "costs": 0.4, "slump": 1.2,
    "fall": 1.0, "falls": 1.0, "drop": 1.0, "drops": 1.0, "slide": 1.0, "slides": 1.0,
    "plunge": 1.5, "plunges": 1.5, "tumble": 1.5, "tumbles": 1.5, "sink": 1.2, "sinks": 1.2,
}

NEGATORS = {"no", "not", "never", "without", "fails", "failed", "unlikely", "lacks"}
NEGATION_WINDOW = 3
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


@lru_cache(maxsize=200_000)
def _score_tokens(tokens: tuple[str, ...]) -> tuple[float, float]:
    pos = neg = 0.0
    last_neg = -10
    for i, tok in enumerate(tokens):
        if tok in NEGATORS:
            last_neg = i
            continue
        flip = (i - last_neg) <= NEGATION_WINDOW
        if tok in POSITIVE:
            if flip:
                neg += POSITIVE[tok]
            else:
                pos += POSITIVE[tok]
        elif tok in NEGATIVE:
            if flip:
                pos += 0.5 * NEGATIVE[tok]  # "no losses" is mildly good, not great
            else:
                neg += NEGATIVE[tok]
    return pos, neg


def score_text(text: str) -> float:
    """Score in [-1, 1]. 0 means nothing recognised or perfectly balanced."""
    pos, neg = _score_tokens(tuple(TOKEN.findall(text.lower())))
    return (pos - neg) / (pos + neg + 1.0)


class LexiconScorer:
    name = "lexicon"

    def score(self, headlines: pd.Series | list[str]) -> np.ndarray:
        return np.fromiter((score_text(h) for h in headlines), dtype=float,
                           count=len(headlines))
