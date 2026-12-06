"""Synthetic Indian-style corporate bond universe with a known ground truth.

True credit spread (bps) over the G-Sec curve is
    spread = rating_base * tenor_factor + sector_adj + liquidity_premium + eps
where eps is heavy-tailed (Student-t, df=5) with scale growing in illiquidity.
The *observed label* is the price implied by that spread, so calibration of any
model can be checked against a documented data-generating process.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bond import price_from_spread

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB"]
RATING_BASE_BPS = dict(zip(RATINGS, [60, 95, 130, 175, 230, 300, 380, 480, 600]))
SECTORS = ["NBFC", "Infra", "Manufacturing", "Utilities", "Real Estate", "Banking"]
SECTOR_ADJ_BPS = dict(zip(SECTORS, [15, 5, 0, -15, 60, -10]))

FEATURES = ["rating", "sector", "tenor", "coupon", "issue_size_cr",
            "days_since_trade", "gsec_yield"]
REQUIRED_COLUMNS = FEATURES + ["freq"]


def gsec_yield(tenor, shift: float = 0.0):
    """Nelson-Siegel-style benchmark curve (decimal), parallel `shift` allowed."""
    t = np.asarray(tenor, float)
    b0, b1, b2, lam = 0.0725, -0.015, 0.008, 2.0
    x = t / lam
    load1 = (1 - np.exp(-x)) / x
    return b0 + b1 * load1 + b2 * (load1 - np.exp(-x)) + shift


def _tenor_factor(t):
    return 0.7 + 0.3 * np.log1p(t) / np.log1p(10)


def true_spread_bps(df: pd.DataFrame) -> np.ndarray:
    """Noise-free expected spread implied by features (ground-truth mean)."""
    base = df["rating"].map(RATING_BASE_BPS).to_numpy(float)
    sect = df["sector"].map(SECTOR_ADJ_BPS).to_numpy(float)
    illiq = illiquidity(df)
    return base * _tenor_factor(df["tenor"].to_numpy(float)) + sect + 40.0 * illiq


def illiquidity(df: pd.DataFrame) -> np.ndarray:
    """0 (liquid) .. 1 (very illiquid): stale trades + small issue size."""
    stale = np.clip(np.log1p(df["days_since_trade"].to_numpy(float)) / np.log1p(365), 0, 1)
    size = df["issue_size_cr"].astype(float).where(lambda x: x > 0).to_numpy()
    small = 1.0 - np.clip(np.log(size / 50) / np.log(40), 0, 1)
    return np.clip(0.65 * stale + 0.35 * small, 0.0, 1.0)


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if (df["tenor"] <= 0).any():
        raise ValueError("tenor must be > 0")
    if not df["rating"].isin(RATINGS).all():
        raise ValueError("unknown rating present")


def generate_bonds(n: int, seed: int, curve_shift: float = 0.0, spread_shift_bps: float = 0.0,
                   noise_mult: float = 1.0) -> pd.DataFrame:
    """spread_shift_bps / noise_mult simulate a market-stress regime (used to test drift alarms)."""
    rng = np.random.default_rng(seed)
    p_rating = np.array([.08, .12, .18, .15, .13, .12, .09, .08, .05])
    df = pd.DataFrame({
        "rating": rng.choice(RATINGS, n, p=p_rating / p_rating.sum()),
        "sector": rng.choice(SECTORS, n),
        "tenor": np.round(rng.uniform(0.5, 10.0, n), 3),
        "coupon": np.round(rng.uniform(0.07, 0.115, n), 4),
        "issue_size_cr": np.round(np.exp(rng.uniform(np.log(25), np.log(2000), n)), 1),
        "days_since_trade": np.round(rng.exponential(60, n)).clip(0, 720).astype(int),
        "freq": rng.choice([1, 2], n, p=[0.6, 0.4]),
    })
    df["gsec_yield"] = gsec_yield(df["tenor"], curve_shift)
    illiq = illiquidity(df)
    mean_bps = true_spread_bps(df) + spread_shift_bps
    scale = noise_mult * (6.0 + 28.0 * illiq)                      # heteroscedastic noise (bps)
    eps = rng.standard_t(5, n) * scale * np.sqrt(3 / 5)  # unit-variance t scaling
    df["true_spread_bps"] = np.maximum(mean_bps + eps, 5.0)
    prices = price_from_spread(df["gsec_yield"], df["true_spread_bps"],
                               df["coupon"], df["tenor"], df["freq"])
    df["price"] = np.round(prices, 4)
    return df
