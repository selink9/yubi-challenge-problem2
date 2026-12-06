"""Realistic data-quality problems, injected on purpose, to PROVE the cleaning
layer works.  `messify` turns a clean frame into something that looks like a raw
export; `run_robustness` compares three pipelines on the same clean held-out test:

    clean      : trained on perfect data (the ceiling)
    cleaned    : trained on messy data -> preprocess.clean -> model
    minimal    : trained on messy data with basic hygiene only (names, numbers,
                 rating text, units, tenor > 0) - no validity rules, no de-dup,
                 no outlier trimming, no curve fill.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .conformal import ConformalValuer
from .data import RATINGS, generate_bonds
from .evaluation import coverage, mean_width
from .models import SpreadGBM, observed_spread_bps, split_frame
from .preprocess import _REV, clean, normalize_rating

SECTOR_VARIANTS = {"Infra": ["Infrastructure", "infra", "INFRA"], "Utilities": ["Power", "utilities"],
                   "Real Estate": ["Realty", "real estate"], "Banking": ["Bank", "Banks"],
                   "NBFC": ["nbfc", "NBFC"], "Manufacturing": ["manufacturing", "Manufacturing"]}


def messify(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(df)
    pre = rng.choice(["", "", "", "CRISIL ", "ICRA ", "[ICRA]", "IND "], n)
    suf = rng.choice(["", "", "", "(CE)", "/Stable", " (SO)"], n)
    d = pd.DataFrame({
        "ISIN": [f"INE{i:09d}" for i in range(n)],
        "Credit Rating": [p + r + s for p, r, s in zip(pre, df["rating"], suf)],
        "Sector": [rng.choice(SECTOR_VARIANTS[s]) for s in df["sector"]],
        "Residual Maturity": df["tenor"].to_numpy(),
        "Coupon (%)": df["coupon"].to_numpy() * 100,
        "Issue Size (Cr)": df["issue_size_cr"].to_numpy(),
        "Days Since Last Trade": df["days_since_trade"].astype(float).to_numpy(),
        "Benchmark Yield (%)": df["gsec_yield"].to_numpy() * 100,
        "Coupon Frequency": df["freq"].map({1: "Annual", 2: "Semi-Annual"}).to_numpy(),
        "Clean Price": df["price"].to_numpy(),
    })
    u = lambda p: rng.random(n) < p
    d.loc[u(0.04), "Days Since Last Trade"] = np.nan
    m = u(0.03); d.loc[m, "Issue Size (Cr)"] = rng.choice([0, -1], m.sum())
    d.loc[u(0.01), "Residual Maturity"] = -0.5                    # already matured
    m = u(0.015); d.loc[m, "Credit Rating"] = rng.choice(["BBB-", "D", "NR", "A1+"], m.sum())
    d.loc[u(0.01), "Sector"] = np.nan
    d.loc[u(0.03), "Coupon Frequency"] = np.nan
    d.loc[u(0.02), "Benchmark Yield (%)"] = np.nan
    ff = u(0.01)                                                   # fat-finger prices
    d.loc[ff, "Clean Price"] = d.loc[ff, "Clean Price"] * rng.choice([10, 0.1, -1], ff.sum())
    sp = u(0.015) & ~ff                                            # stale / wrong quotes
    d.loc[sp, "Clean Price"] = d.loc[sp, "Clean Price"] + rng.choice([-18.0, 18.0], sp.sum())
    dup = d.sample(frac=0.04, random_state=seed)                   # exact duplicates
    return pd.concat([d, dup]).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)


def minimal_hygiene(raw: pd.DataFrame) -> pd.DataFrame:
    import re
    d = raw.copy()
    d.columns = [_REV.get(re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_"), c) for c in d.columns]
    d["rating"] = d["rating"].map(normalize_rating)
    for c in ["tenor", "coupon", "issue_size_cr", "days_since_trade", "gsec_yield", "price"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["coupon", "gsec_yield"]:
        d[c] = np.where(d[c] > 1, d[c] / 100, d[c])
    d["freq"] = d["freq"].map({"Annual": 1, "Semi-Annual": 2}).fillna(1).astype(int)
    d["sector"] = d["sector"].map(lambda s: s if s in ("NBFC", "Infra", "Manufacturing", "Utilities",
                                                       "Real Estate", "Banking") else np.nan)
    d = d[d["rating"].isin(RATINGS) & (d["tenor"] > 0) & d["price"].notna() & d["gsec_yield"].notna()
          & d["coupon"].notna()]
    return d.reset_index(drop=True)


def run_robustness(n: int = 4000, seed: int = 5) -> pd.DataFrame:
    clean_df = generate_bonds(n, seed)
    tr, cal, te = split_frame(clean_df)
    raw = messify(pd.concat([tr, cal]), seed)
    rows = []

    def score(name, train, calib, trim, n_in, n_used):
        cv = ConformalValuer(0.10, trim_outliers=trim).fit(train, calib)
        iv = cv.predict(te)
        mae = float(np.abs(cv.point_.predict_spread(te) - observed_spread_bps(te)).mean())
        rows.append({"pipeline": name, "rows_in": n_in, "rows_used": n_used, "MAE_spread_bps": round(mae, 2),
                     "coverage_90": round(coverage(te, iv), 3), "mean_width": round(mean_width(iv), 2)})

    score("clean data (ceiling)", tr, cal, True, len(tr) + len(cal), len(tr) + len(cal))
    cdf, _ = clean(raw)
    a, b, _ = split_frame(cdf, fracs=(0.67, 0.33, 0.0))
    score("messy -> full cleaning", a, b, True, len(raw), len(cdf))
    mdf = minimal_hygiene(raw)
    a, b, _ = split_frame(mdf, fracs=(0.67, 0.33, 0.0))
    score("messy -> minimal hygiene", a, b, False, len(raw), len(mdf))
    return pd.DataFrame(rows)
