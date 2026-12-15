"""FinBERT scorer (ProsusAI/finbert) with an on-disk cache.

Needs `transformers` and `torch`, and downloads ~440 MB of weights the first
time. Scores are p(positive) - p(negative), so they live in [-1, 1] like the
lexicon scores and the rest of the pipeline doesn't care which one you used.

Scoring is the slow part of any real-data run on a CPU, so every score is cached by a hash of the headline text. Re-runs
with new models or settings only pay for headlines they haven't seen.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class FinBertScorer:
    name = "finbert"

    def __init__(self, model_name: str = "ProsusAI/finbert", cache: str | Path | None = "cache/finbert.csv",
                 batch_size: int = 32, device: str | None = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_path = Path(cache) if cache else None
        self.device = device
        self._model = None
        self._cache: dict[str, float] = {}
        if self.cache_path and self.cache_path.exists():
            c = pd.read_csv(self.cache_path, dtype={"key": str})
            self._cache = dict(zip(c["key"], c["score"]))

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()
        self._torch = torch
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(dev)
        self.device = dev
        labels = {v.lower(): k for k, v in self._model.config.id2label.items()}
        self._pos, self._neg = labels["positive"], labels["negative"]

    def _run(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            self._load()
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            enc = self._tok(batch, padding=True, truncation=True, max_length=64,
                            return_tensors="pt").to(self.device)
            with self._torch.no_grad():
                p = self._model(**enc).logits.softmax(-1).cpu().numpy()
            out.append(p[:, self._pos] - p[:, self._neg])
        return np.concatenate(out) if out else np.empty(0)

    def score(self, headlines) -> np.ndarray:
        headlines = list(headlines)
        keys = [_key(h) for h in headlines]
        todo = sorted({k: h for k, h in zip(keys, headlines) if k not in self._cache}.items())
        if todo:
            scores = self._run([h for _, h in todo])
            new = {k: float(s) for (k, _), s in zip(todo, scores)}
            self._cache.update(new)
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"key": list(new), "score": list(new.values())}).to_csv(
                    self.cache_path, mode="a", header=not self.cache_path.exists(), index=False)
        return np.array([self._cache[k] for k in keys])


def get_scorer(name: str, **kw):
    if name == "lexicon":
        from .lexicon import LexiconScorer
        return LexiconScorer()
    if name == "finbert":
        return FinBertScorer(**kw)
    raise ValueError(f"unknown scorer {name!r}")
