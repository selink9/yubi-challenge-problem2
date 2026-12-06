"""Deterministic bond maths: yield <-> clean price (per 100 face).

Conventions (stated assumptions, see SUBMISSION.md):
  * Fixed coupon, `freq` payments/year, redemption at par (100).
  * Remaining life `tenor` in years. Cash flows fall at tenor - k/freq.
  * Periodic compounding: DF(t) = (1 + y/freq) ** (-t*freq).
  * Clean price = dirty price - accrued interest (linear within the period).
All functions are vectorised and pure (no randomness, no global state).
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-9


def _grid(tenor: np.ndarray, freq: int):
    """Return (times, mask, accrued_fraction) for each bond."""
    tenor = np.asarray(tenor, dtype=float)
    if np.any(tenor <= 0):
        raise ValueError("tenor must be > 0")
    k_max = int(np.ceil(tenor.max() * freq))
    k = np.arange(k_max)[None, :]
    times = tenor[:, None] - k / freq
    mask = times > _EPS
    # years-fraction of the *next* coupon period still to run, in (0, 1]
    next_frac = tenor * freq - (np.ceil(tenor * freq - _EPS) - 1)
    return times, mask, 1.0 - next_frac


def dirty_clean_price(y, coupon, tenor, freq: int = 2):
    """Return (clean, dirty) prices for yield y (decimal), coupon (decimal)."""
    scalar = all(np.ndim(v) == 0 for v in (y, coupon, tenor))
    y, coupon, tenor = (np.atleast_1d(a) for a in np.broadcast_arrays(
        np.asarray(y, float), np.asarray(coupon, float), np.asarray(tenor, float)))
    times, mask, acc_frac = _grid(tenor, freq)
    cf = np.where(mask, (coupon / freq * 100.0)[:, None], 0.0)
    cf[:, 0] += 100.0                      # principal at maturity (k = 0)
    base = 1.0 + y / freq
    if np.any(base <= 0):
        raise ValueError("yield too negative")
    dfs = np.where(mask, base[:, None] ** (-times * freq), 0.0)
    dirty = (cf * dfs).sum(axis=1)
    accrued = coupon / freq * 100.0 * acc_frac
    clean = dirty - accrued
    return (clean[0], dirty[0]) if scalar else (clean, dirty)


def clean_price(y, coupon, tenor, freq: int = 2):
    return dirty_clean_price(y, coupon, tenor, freq)[0]


def yield_from_price(price, coupon, tenor, freq: int = 2, lo=-0.05, hi=1.5, iters=80):
    """Vectorised bisection (price is strictly decreasing in yield)."""
    price, coupon, tenor = (np.broadcast_arrays(
        np.asarray(price, float), np.asarray(coupon, float), np.asarray(tenor, float)))
    lo_a = np.full(price.shape, lo)
    hi_a = np.full(price.shape, hi)
    for _ in range(iters):
        mid = 0.5 * (lo_a + hi_a)
        too_high = clean_price(mid, coupon, tenor, freq) > price  # price too high -> raise y
        lo_a = np.where(too_high, mid, lo_a)
        hi_a = np.where(too_high, hi_a, mid)
    return 0.5 * (lo_a + hi_a)


def price_from_spread(gsec_yield, spread_bps, coupon, tenor, freq):
    """Clean price from benchmark yield + spread; `freq` may differ per bond."""
    gsec_yield, spread_bps, coupon, tenor, freq = (
        np.asarray(a, float) for a in np.broadcast_arrays(
            gsec_yield, spread_bps, coupon, tenor, freq))
    out = np.empty(gsec_yield.shape)
    for f in np.unique(freq):
        m = freq == f
        out[m] = clean_price(gsec_yield[m] + spread_bps[m] / 1e4, coupon[m], tenor[m], int(f))
    return out


def spread_from_price(price, gsec_yield, coupon, tenor, freq):
    """Inverse of price_from_spread (spread in bps)."""
    price, gsec_yield, coupon, tenor, freq = (
        np.asarray(a, float) for a in np.broadcast_arrays(
            price, gsec_yield, coupon, tenor, freq))
    out = np.empty(price.shape)
    for f in np.unique(freq):
        m = freq == f
        out[m] = (yield_from_price(price[m], coupon[m], tenor[m], int(f)) - gsec_yield[m]) * 1e4
    return out
