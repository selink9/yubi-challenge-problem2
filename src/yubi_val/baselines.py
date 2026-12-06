"""Rival interval methods, used to show WHY conformal calibration is needed.

Plain quantile regression: two boosted models predict the 5th and 95th percentile
directly. It is popular, but nothing checks that its "90%" interval really holds
90% of the time on new data, so it is usually over- or under-confident.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .bond import price_from_spread
from .conformal import ConformalValuer
from .data import generate_bonds
from .evaluation import coverage, coverage_by_liquidity, mean_width
from .models import SEED, SpreadGBM, make_features, observed_spread_bps, split_frame


class QuantileRegressionIntervals:
    name = "quantile regression (uncalibrated)"

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha

    def _m(self, q):
        return lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.03,
                                 num_leaves=15, min_child_samples=20, random_state=SEED, n_jobs=1,
                                 deterministic=True, force_row_wise=True, verbose=-1)

    def fit(self, train: pd.DataFrame):
        X, y = make_features(train), observed_spread_bps(train)
        self.mid_ = SpreadGBM().fit(train)
        self.lo_, self.hi_ = self._m(self.alpha / 2).fit(X, y), self._m(1 - self.alpha / 2).fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X, mid = make_features(df), self.mid_.predict_spread(df)
        lo = np.maximum(np.minimum(self.lo_.predict(X), mid), 1.0)
        hi = np.maximum(self.hi_.predict(X), mid)
        a = (df["gsec_yield"], df["coupon"], df["tenor"], df["freq"])
        return pd.DataFrame({"price": price_from_spread(a[0], mid, *a[1:]),
                             "price_lo": price_from_spread(a[0], hi, *a[1:]),
                             "price_hi": price_from_spread(a[0], lo, *a[1:])}, index=df.index)


def compare_interval_methods(n: int = 3000, seeds=range(500, 504), alpha: float = 0.10) -> pd.DataFrame:
    """Pool several independent datasets so per-group numbers are not small-sample noise."""
    acc: dict = {}

    def add(name, te, iv):
        t = coverage_by_liquidity(te, iv)
        a = acc.setdefault(name, {"hit": 0.0, "n": 0, "w": [], "q4h": 0.0, "q4n": 0})
        a["hit"] += coverage(te, iv) * len(te); a["n"] += len(te); a["w"].append(mean_width(iv))
        a["q4h"] += t.coverage.iloc[-1] * t.n.iloc[-1]; a["q4n"] += t.n.iloc[-1]

    for seed in seeds:
        tr, cal, te = split_frame(generate_bonds(n, seed))
        add("quantile regression (uncalibrated)", te, QuantileRegressionIntervals(alpha).fit(tr).predict(te))
        add("conformal, constant width", te, ConformalValuer(alpha, normalised=False, groups=1).fit(tr, cal).predict(te))
        cv = ConformalValuer(alpha, groups=1).fit(tr, cal)
        add("conformal, adaptive width", te, cv.predict(te))
        cv.groups = 4
        cv._calibrate(cal)
        add("conformal, adaptive + per-liquidity-group", te, cv.predict(te))
    return pd.DataFrame([{"method": k, "overall_coverage": v["hit"] / v["n"],
                          "least_liquid_coverage": v["q4h"] / v["q4n"],
                          "mean_width": float(np.mean(v["w"]))} for k, v in acc.items()]).round(3)
