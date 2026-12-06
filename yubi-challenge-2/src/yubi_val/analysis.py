"""Exploratory data profile of a *cleaned* frame (feeds the report)."""
from __future__ import annotations

import pandas as pd

from .data import RATINGS
from .models import make_features, observed_spread_bps


def profile(df: pd.DataFrame) -> dict:
    cols = [c for c in ["rating", "sector", "tenor", "coupon", "issue_size_cr",
                        "days_since_trade", "gsec_yield", "price"] if c in df]
    num = [c for c in ["tenor", "coupon", "issue_size_cr", "days_since_trade", "price"] if c in df]
    out = {
        "n_rows": len(df),
        "missing_pct": {c: round(float(df[c].isna().mean() * 100), 2) for c in cols},
        "numeric": df[num].describe(percentiles=[0.5]).T[["min", "50%", "mean", "max"]].round(3).to_dict("index"),
        "rating_counts": df["rating"].value_counts().reindex(RATINGS).fillna(0).astype(int).to_dict(),
        "stale_over_90d_pct": round(float((df["days_since_trade"] > 90).mean() * 100), 1),
    }
    if "price" in df:
        s = pd.Series(observed_spread_bps(df), index=df.index)
        g = s.groupby(df["rating"])
        t = pd.DataFrame({"n": g.size(), "median": g.median(), "p10": g.quantile(0.10),
                          "p90": g.quantile(0.90)}).reindex(RATINGS).dropna()
        out["spread_by_rating"] = t.round(1).to_dict("index")
        f = make_features(df).assign(spread=s)
        out["spearman_with_spread"] = f.corr(method="spearman")["spread"].drop("spread").round(3).to_dict()
    return out
