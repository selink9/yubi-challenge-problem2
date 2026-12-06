"""Calibration diagnostics: marginal coverage, coverage by liquidity, curves."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import illiquidity


def coverage(df: pd.DataFrame, iv: pd.DataFrame) -> float:
    p = df["price"].to_numpy()
    return float(((p >= iv["price_lo"].to_numpy()) & (p <= iv["price_hi"].to_numpy())).mean())


def mean_width(iv: pd.DataFrame) -> float:
    return float((iv["price_hi"] - iv["price_lo"]).mean())


def coverage_by_liquidity(df: pd.DataFrame, iv: pd.DataFrame, bins: int = 4) -> pd.DataFrame:
    """Coverage and width per illiquidity quartile (Q1 = most liquid)."""
    q = pd.qcut(illiquidity(df), bins, labels=[f"Q{i + 1}" for i in range(bins)])
    hit = ((df["price"] >= iv["price_lo"]) & (df["price"] <= iv["price_hi"])).to_numpy()
    width = (iv["price_hi"] - iv["price_lo"]).to_numpy()
    t = pd.DataFrame({"bucket": q, "covered": hit, "width": width})
    return t.groupby("bucket", observed=True).agg(coverage=("covered", "mean"),
                                                  mean_width=("width", "mean"),
                                                  n=("covered", "size")).reset_index()


def calibration_curve(valuer, df: pd.DataFrame,
                      levels=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    rows = [{"nominal": lv, "empirical": coverage(df, valuer.predict(df, alpha=1 - lv))}
            for lv in levels]
    return pd.DataFrame(rows)


def flag_quality(df: pd.DataFrame, iv: pd.DataFrame, err_points: float = 2.0) -> dict:
    """Does `low_confidence` catch the bonds whose point price is badly off?"""
    bad = (iv["price"] - df["price"]).abs().to_numpy() > err_points
    flag = iv["low_confidence"].to_numpy()
    tp = int((bad & flag).sum())
    return {"flag_rate": float(flag.mean()), "bad_rate": float(bad.mean()),
            "precision": tp / max(int(flag.sum()), 1), "recall": tp / max(int(bad.sum()), 1)}
