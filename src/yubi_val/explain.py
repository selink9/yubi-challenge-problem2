"""Explainability: why does the model give this price?

  * drivers      - per-bond contribution of each input to the predicted spread
                   (LightGBM's exact tree contributions, in bps vs the average bond)
  * comparables  - the most similar bonds that actually traded, with their prices,
                   the way a human valuer would justify a number
  * comparable_spread_bps - median spread of the 5 nearest comparables, an
                   independent sanity check that does not use the boosted model
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import RATINGS, SECTORS
from .models import make_features, observed_spread_bps

W = dict(rating=1 / 2.0, tenor=0.5 / 2.0, sector=0.3, size=0.2, stale=0.1 / np.log(365))


class Comparables:
    """Nearest traded bonds under a transparent, hand-weighted distance
    (2 rating notches ~ 1.0, 2 years of tenor ~ 0.5, sector mismatch 0.3, ...)."""

    def __init__(self, reference: pd.DataFrame):
        r = reference.reset_index(drop=True)
        f = make_features(r)
        self.ref_ = r
        self.F_ = f.to_numpy(float)
        self.spread_ = observed_spread_bps(r)

    def _dist(self, q: np.ndarray) -> np.ndarray:           # q: (m, 5) feature rows
        F = self.F_[None, :, :]
        d = np.abs(q[:, None, :] - F)                         # (m, n, 5): rating, sector, tenor, size, stale
        d = np.nan_to_num(d, nan=0.0)                         # unknown component = neutral
        sector_mismatch = (q[:, None, 1] != F[:, :, 1]).astype(float)
        sector_mismatch = np.where(np.isnan(q[:, None, 1]) | np.isnan(F[:, :, 1]), 0.0, sector_mismatch)
        return (W["rating"] * d[:, :, 0] + W["tenor"] * d[:, :, 2] + W["sector"] * sector_mismatch
                + W["size"] * d[:, :, 3] / np.log(10) +
                W["stale"] * np.abs(np.log1p(np.nan_to_num(q[:, None, 4])) - np.log1p(np.nan_to_num(F[:, :, 4]))))

    def nearest(self, df: pd.DataFrame, k: int = 5, chunk: int = 400) -> np.ndarray:
        q = make_features(df).to_numpy(float)
        out = []
        for i in range(0, len(q), chunk):
            d = self._dist(q[i:i + chunk])
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]
            order = np.take_along_axis(d, idx, axis=1).argsort(axis=1)
            out.append(np.take_along_axis(idx, order, axis=1))
        return np.vstack(out) if out else np.empty((0, k), int)

    def describe(self, df: pd.DataFrame, k: int = 3, k_median: int = 5) -> pd.DataFrame:
        nn = self.nearest(df, max(k, k_median))
        txt, med = [], []
        for row in nn:
            r = self.ref_.iloc[row[:k]]
            txt.append(" | ".join(f"{b.rating} {b.sector if isinstance(b.sector, str) else 'n/a'} {b.tenor:.1f}y "
                                  f"{s:.0f}bp @{b.price:.2f}" for b, s in zip(r.itertuples(), self.spread_[row[:k]])))
            med.append(float(np.median(self.spread_[row[:k_median]])))
        return pd.DataFrame({"comparables": txt, "comparable_spread_bps": med}, index=df.index)


def drivers(valuer, df: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Largest contributions to this bond's predicted spread, in bps vs the average bond."""
    X = make_features(df)
    contrib = valuer.point_.model_.predict(X, pred_contrib=True)       # (n, features + bias)
    base, c = contrib[:, -1], contrib[:, :-1]
    names = list(X.columns)

    def label(col, row):
        v = row[col]
        if pd.isna(v):
            return {"rating_ord": "rating n/a", "sector_ord": "sector n/a", "tenor": "tenor n/a",
                    "log_issue_size": "size n/a", "days_since_trade": "last trade n/a"}[col]
        if col == "rating_ord":
            return f"rating {RATINGS[int(v)]}"
        if col == "sector_ord":
            return f"sector {SECTORS[int(v)]}"
        if col == "tenor":
            return f"tenor {v:.1f}y"
        if col == "log_issue_size":
            return f"issue size {np.exp(v):.0f} cr"
        return f"{v:.0f} days since trade"

    out = []
    for i in range(len(df)):
        row = X.iloc[i]
        order = np.argsort(-np.abs(c[i]))[:top]
        out.append(", ".join(f"{label(names[j], row)} ({c[i, j]:+.0f} bps)" for j in order))
    return pd.DataFrame({"drivers": out, "model_avg_spread_bps": np.round(base, 1)}, index=df.index)


def explain(valuer, comparables: Comparables, df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([drivers(valuer, df), comparables.describe(df)], axis=1)
