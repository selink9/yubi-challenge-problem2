"""Point-estimate models. Both predict the credit *spread* (bps) over the G-Sec
curve; spread is converted to a clean price with the deterministic bond maths.

Why spread, not price: price depends mechanically on tenor/coupon/curve, which we
already know exactly. The model only has to learn the credit/liquidity part.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from .bond import price_from_spread, spread_from_price
from .data import RATINGS, SECTORS, validate_schema

SEED = 42
TENOR_BINS = [0, 1, 2, 3, 5, 7, 10, np.inf]


def observed_spread_bps(df: pd.DataFrame) -> np.ndarray:
    """Training target: spread implied by the *observed price* (no ground truth used)."""
    return spread_from_price(df["price"], df["gsec_yield"], df["coupon"], df["tenor"], df["freq"])


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric feature matrix. Unknown categories / missing values become NaN."""
    rating_ord = df["rating"].map({r: i for i, r in enumerate(RATINGS)})
    sector_ord = df["sector"].map({s: i for i, s in enumerate(SECTORS)})
    return pd.DataFrame({
        "rating_ord": rating_ord.astype(float),
        "sector_ord": sector_ord.astype(float),
        "tenor": df["tenor"].astype(float),
        "log_issue_size": np.log(df["issue_size_cr"].astype(float).where(lambda x: x > 0)),
        "days_since_trade": df["days_since_trade"].astype(float),
    })


def split_frame(df: pd.DataFrame, seed: int = SEED, fracs=(0.5, 0.25, 0.25)):
    """Random train / calibration / test split (calibration is used for conformal)."""
    idx = np.random.default_rng(seed).permutation(len(df))
    a = int(fracs[0] * len(df))
    b = a + int(fracs[1] * len(df))
    return df.iloc[idx[:a]], df.iloc[idx[a:b]], df.iloc[idx[b:]]


class BucketBaseline:
    """Median spread by (rating, tenor bucket) -> rating -> global (fallback chain)."""
    name = "baseline"

    def fit(self, df: pd.DataFrame):
        validate_schema(df)
        t = pd.DataFrame({"rating": df["rating"].to_numpy(),
                          "bucket": pd.cut(df["tenor"], TENOR_BINS, labels=False).to_numpy(),
                          "y": observed_spread_bps(df)})
        self.global_ = float(t["y"].median())
        self.by_rating_ = t.groupby("rating")["y"].median().to_dict()
        self.by_cell_ = t.groupby(["rating", "bucket"])["y"].median().to_dict()
        return self

    def predict_spread(self, df: pd.DataFrame) -> np.ndarray:
        buckets = pd.cut(df["tenor"], TENOR_BINS, labels=False).to_numpy()
        out = []
        for r, b in zip(df["rating"].to_numpy(), buckets):
            out.append(self.by_cell_.get((r, b), self.by_rating_.get(r, self.global_)))
        return np.asarray(out, float)


class SpreadGBM:
    """LightGBM regressor with a monotone constraint: worse rating => wider spread."""
    name = "lightgbm"

    def __init__(self, **overrides):
        self.params = dict(
            n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
            monotone_constraints=[1, 0, 0, 0, 0],   # order of make_features columns
            random_state=SEED, n_jobs=1, deterministic=True, force_row_wise=True,
            verbose=-1)
        self.params.update(overrides)

    def fit(self, df: pd.DataFrame):
        validate_schema(df)
        self.model_ = lgb.LGBMRegressor(**self.params).fit(make_features(df), observed_spread_bps(df))
        return self

    def predict_spread(self, df: pd.DataFrame, X: pd.DataFrame | None = None) -> np.ndarray:
        X = make_features(df) if X is None else X       # callers may pass pre-built features
        return np.maximum(self.model_.predict(X), 1.0)   # spread floor 1 bp


def predict_price(model, df: pd.DataFrame) -> np.ndarray:
    return price_from_spread(df["gsec_yield"], model.predict_spread(df),
                             df["coupon"], df["tenor"], df["freq"])


def point_metrics(model, df: pd.DataFrame) -> dict:
    """Error vs the observed price/spread (what a real desk would see)."""
    sp_err = model.predict_spread(df) - observed_spread_bps(df)
    px_err = predict_price(model, df) - df["price"].to_numpy()
    return {"model": model.name,
            "MAE_price": float(np.abs(px_err).mean()),
            "MedAE_price": float(np.median(np.abs(px_err))),        # robust to a few bad quotes
            "RMSE_price": float(np.sqrt((px_err ** 2).mean())),
            "MAE_spread_bps": float(np.abs(sp_err).mean()),
            "MedAE_spread_bps": float(np.median(np.abs(sp_err)))}
