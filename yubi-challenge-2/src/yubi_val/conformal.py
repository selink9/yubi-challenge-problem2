"""Normalised split-conformal prediction on top of the spread model.

Recipe
  1. Point model  f(x)   : SpreadGBM fitted on the TRAIN split.
  2. Difficulty   s(x)   : a second GBM predicting |residual|. It is trained on
                           out-of-fold (cross-fitted) train residuals, because
                           in-sample residuals of a boosted model are too small.
  3. Scores on the held-out CALIBRATION split:  r_i = |y_i - f(x_i)| / max(s(x_i), floor)
  4. q = the ceil((n+1)(1-alpha))-th smallest score  (finite-sample correction).
  5. Interval in spread space: f(x) +/- q * s(x).  Price is strictly decreasing in
     spread, so the price interval is the mapped interval (coverage is preserved).

Optional Mondrian (group-wise) calibration: the calibration scores are split into
liquidity groups and one quantile is taken per group, so each group gets its own
coverage guarantee, not just the average over all bonds.

Guarantee (exchangeable data): P(y in interval) >= 1 - alpha, for any model quality.
Normalising by s(x) makes the intervals adaptive: illiquid bonds get wider bands,
which is what keeps coverage close to nominal *within* liquidity buckets too.
"""
from __future__ import annotations

import math

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .bond import price_from_spread
from .data import illiquidity
from .models import SEED, SpreadGBM, make_features, observed_spread_bps
from .preprocess import trim_label_outliers

SIGMA_FLOOR_BPS = 1.0
SPREAD_FLOOR_BPS = 1.0
FEATURE_COLS = ["rating", "sector", "tenor", "issue_size_cr", "days_since_trade"]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """ceil((n+1)(1-alpha))-th smallest score; raises if n is too small for alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    n = len(scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        raise ValueError(f"calibration set too small ({n}) for alpha={alpha}")
    return float(np.sort(scores)[k - 1])


class ConformalValuer:
    def __init__(self, alpha: float = 0.10, normalised: bool = True, n_folds: int = 5,
                 flag_quantile: float = 0.90, trim_outliers: bool = True, groups: int = 4):
        self.alpha, self.normalised = alpha, normalised
        self.n_folds, self.flag_quantile = n_folds, flag_quantile
        self.trim_outliers = trim_outliers
        self.groups = max(int(groups), 1)

    # -- fitting ---------------------------------------------------------
    def _sigma_model(self):
        return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7,
                                 min_child_samples=30, subsample=0.8, subsample_freq=1,
                                 random_state=SEED, n_jobs=1, deterministic=True,
                                 force_row_wise=True, verbose=-1)

    def fit(self, train: pd.DataFrame, cal: pd.DataFrame):
        self.n_trimmed_ = 0
        if self.trim_outliers:                      # train split only; calibration untouched
            train, self.n_trimmed_ = trim_label_outliers(train)
        self.tenor_range_ = (float(train["tenor"].min()), float(train["tenor"].max()))
        self.point_ = SpreadGBM().fit(train)
        y = observed_spread_bps(train)
        if self.normalised:
            oof = np.empty(len(train))
            for tr_i, va_i in KFold(self.n_folds, shuffle=True, random_state=SEED).split(train):
                m = SpreadGBM().fit(train.iloc[tr_i])
                oof[va_i] = np.abs(y[va_i] - m.predict_spread(train.iloc[va_i]))
            self.sigma_ = self._sigma_model().fit(make_features(train), oof)
        return self._calibrate(cal)

    def _calibrate(self, cal: pd.DataFrame):
        """(Re)compute conformal scores on a calibration set. Cheap: no model is retrained."""
        self.cal_, self._thr, self._qc = cal, {}, {}
        self.edges_ = (np.nanquantile(illiquidity(cal), np.linspace(0, 1, self.groups + 1)[1:-1])
                       if self.groups > 1 else np.array([]))
        self.cal_scores_ = self.scores(cal)
        self.cal_group_ = self._group(cal)
        return self

    def scores(self, df: pd.DataFrame) -> np.ndarray:
        """Normalised absolute errors on labelled bonds (what the calibration quantile is built from)."""
        return np.abs(observed_spread_bps(df) - self.point_.predict_spread(df)) / self._sigma(df)

    def recalibrate(self, new_labeled: pd.DataFrame):
        """Adapt the intervals to a new market regime using fresh observed prices."""
        return self._calibrate(new_labeled)

    def _group(self, df: pd.DataFrame) -> np.ndarray:
        il = illiquidity(df)
        g = np.searchsorted(self.edges_, il, side="right")
        return np.where(np.isnan(il), self.groups - 1, g)       # unknown liquidity -> widest group

    def _q(self, alpha: float) -> np.ndarray:
        key = round(alpha, 6)
        if key not in self._qc:
            qg = conformal_quantile(self.cal_scores_, alpha)
            qs = []
            for g in range(self.groups):
                s = self.cal_scores_[self.cal_group_ == g]
                try:
                    qs.append(conformal_quantile(s, alpha) if self.groups > 1 else qg)
                except ValueError:                               # too few points in this group
                    qs.append(qg)
            self._qc[key] = np.array(qs)
        return self._qc[key]

    def _sigma(self, df: pd.DataFrame, X: pd.DataFrame | None = None) -> np.ndarray:
        if not self.normalised:
            return np.ones(len(df))
        return np.maximum(self.sigma_.predict(make_features(df) if X is None else X), SIGMA_FLOOR_BPS)

    # -- prediction ------------------------------------------------------
    def _core(self, df: pd.DataFrame, alpha: float, X: pd.DataFrame | None = None) -> pd.DataFrame:
        X = make_features(df) if X is None else X
        q = self._q(alpha)[self._group(df)]
        mid, sig = self.point_.predict_spread(df, X), self._sigma(df, X)
        lo = np.maximum(mid - q * sig, SPREAD_FLOOR_BPS)
        hi = mid + q * sig
        n = len(df)
        rep = lambda v: np.tile(np.asarray(v, float), 3)        # one stacked pricing call, not three
        p = price_from_spread(rep(df["gsec_yield"]), np.concatenate([mid, hi, lo]), rep(df["coupon"]),
                              rep(df["tenor"]), rep(df["freq"]))
        return pd.DataFrame({
            "price": p[:n], "price_lo": p[n:2 * n],              # wider spread -> lower price
            "price_hi": p[2 * n:], "spread_bps": mid, "spread_lo": lo, "spread_hi": hi}, index=df.index)

    def _width_threshold(self, alpha: float) -> float:
        key = round(alpha, 6)
        if key not in self._thr:
            iv = self._core(self.cal_, alpha)
            self._thr[key] = float(np.quantile(iv["price_hi"] - iv["price_lo"], self.flag_quantile))
        return self._thr[key]

    def predict(self, df: pd.DataFrame, alpha: float | None = None) -> pd.DataFrame:
        """Price, interval and an explainable low-confidence flag.

        Flag reasons: missing_features, tenor_out_of_range (extrapolation), and
        wide_interval (price-space width in the top decile of calibration widths).
        """
        alpha = self.alpha if alpha is None else alpha
        X = make_features(df)                                    # built once, reused everywhere
        out = self._core(df, alpha, X)
        parts = pd.DataFrame({
            "missing_features": X.isna().any(axis=1).to_numpy(),
            "tenor_out_of_range": ((df["tenor"] < self.tenor_range_[0]) |
                                   (df["tenor"] > self.tenor_range_[1])).to_numpy(),
            "wide_interval": ((out["price_hi"] - out["price_lo"]) >= self._width_threshold(alpha)).to_numpy(),
        }, index=df.index)
        out["flag_reason"] = ["+".join(parts.columns[r]) for r in parts.to_numpy()]
        out["low_confidence"] = out["flag_reason"] != ""
        out["confidence_level"] = 1.0 - alpha
        return out
