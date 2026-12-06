"""Data cleaning & validation.  raw CSV -> trusted frame + a full audit trail.

Design rules
  * Every fix or rejection is counted and reported (nothing is changed silently).
  * HARD validity rules (impossible values) apply to every row of every split.
  * Statistical outlier trimming (`trim_label_outliers`) is applied to the TRAIN
    split only. Calibration data is never trimmed, so the conformal coverage
    guarantee stays honest about the data as it really arrives.
  * Rows that cannot be valued are *rejected with a reason*, never dropped silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .bond import spread_from_price
from .data import RATINGS, SECTORS, gsec_yield as default_curve

ALIASES = {
    "isin": ["isin", "security_id"],
    "rating": ["rating", "credit_rating", "issuer_rating", "cr"],
    "sector": ["sector", "industry"],
    "tenor": ["tenor", "residual_maturity", "years_to_maturity", "ttm", "maturity_years"],
    "coupon": ["coupon", "coupon_rate"],
    "issue_size_cr": ["issue_size_cr", "issue_size", "issue_size_crore", "size_cr"],
    "days_since_trade": ["days_since_trade", "days_since_last_trade", "last_trade_age_days"],
    "gsec_yield": ["gsec_yield", "benchmark_yield", "gsec", "g_sec_yield"],
    "freq": ["freq", "coupon_freq", "coupon_frequency", "payment_frequency", "frequency"],
    "price": ["price", "clean_price", "last_price", "observed_price"],
    "maturity_date": ["maturity_date", "maturity", "maturity_dt"],
    "trade_date": ["trade_date", "settlement_date", "as_of_date", "valuation_date"],
}
_REV = {a: k for k, v in ALIASES.items() for a in v}

SECTOR_SYNONYMS = {"nbfc": "NBFC", "infra": "Infra", "infrastructure": "Infra",
                   "manufacturing": "Manufacturing", "utilities": "Utilities",
                   "power": "Utilities", "real estate": "Real Estate", "realty": "Real Estate",
                   "banking": "Banking", "bank": "Banking", "banks": "Banking"}
FREQ_WORDS = {"annual": 1, "yearly": 1, "semi-annual": 2, "semiannual": 2, "semi annual": 2,
              "half-yearly": 2, "half yearly": 2, "quarterly": 4, "monthly": 12}
SUPPORTED_FREQ = (1, 2, 4, 12)
DEFAULT_FREQ = 1
LIMITS = dict(tenor_max=40.0, coupon_max=0.40, price_min=10.0, price_max=300.0,
              spread_min_bps=0.0, spread_max_bps=3000.0)

_AGENCY = re.compile(r"\b(CRISIL|ICRA|CARE|IND|BWR|ACUITE|BRICKWORK|INFOMERICS|FITCH)\b")
_NOISE = re.compile(r"\b(SO|CE|STABLE|POSITIVE|NEGATIVE|WATCH)\b")


def normalize_rating(x) -> str | None:
    """'CRISIL AA+ (CE)/Stable' -> 'AA+'. Returns None if not a long-term rating."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = re.sub(r"[\(\[].*?[\)\]]", "", str(x).upper()).split("/")[0]
    s = re.sub(r"\s+", "", _NOISE.sub("", _AGENCY.sub("", s)))
    return s if re.fullmatch(r"AAA|AA[+-]?|A[+-]?|BBB[+-]?", s) else None


def normalize_sector(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip().lower()
    if s in SECTOR_SYNONYMS:
        return SECTOR_SYNONYMS[s]
    return next((c for c in SECTORS if c.lower() == s), None)


@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    steps: dict = field(default_factory=dict)          # fixes applied (rows touched)
    rejected: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["source_row", "reason"]))

    def add(self, name: str, n) -> None:
        if int(n):
            self.steps[name] = self.steps.get(name, 0) + int(n)

    @property
    def reject_counts(self) -> dict:
        return self.rejected["reason"].value_counts().to_dict()

    def summary(self) -> str:
        lines = [f"rows in {self.rows_in} -> rows out {self.rows_out}"]
        lines += [f"  fixed    {k}: {v}" for k, v in self.steps.items()]
        lines += [f"  rejected {k}: {v}" for k, v in self.reject_counts.items()]
        return "\n".join(lines)


def _num(s: pd.Series, rep: CleaningReport, col: str) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce")
    rep.add(f"unparseable_{col}_set_missing", (out.isna() & s.notna()).sum())
    return out.astype(float)


def _to_decimal(s: pd.Series, rep: CleaningReport, col: str) -> pd.Series:
    pct = (s > 1.0) & (s <= 100.0)             # 9.5 meant 9.5%, not 950%
    rep.add(f"{col}_percent_to_decimal", pct.sum())
    return s.where(~pct, s / 100.0)


def clean(df: pd.DataFrame, labeled: bool = True,
          curve: Callable = default_curve) -> tuple[pd.DataFrame, CleaningReport]:
    rep = CleaningReport(rows_in=len(df))
    d = df.copy().reset_index(drop=True)
    d.columns = [_REV.get(re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_"), c) for c in d.columns]
    d = d.loc[:, ~d.columns.duplicated()]
    if "source_row" not in d:
        d["source_row"] = np.arange(len(d))

    if "tenor" not in d and {"maturity_date", "trade_date"} <= set(d.columns):
        mat = pd.to_datetime(d["maturity_date"], errors="coerce", dayfirst=True)
        trd = pd.to_datetime(d["trade_date"], errors="coerce", dayfirst=True)
        d["tenor"] = (mat - trd).dt.days / 365.25
        rep.add("tenor_from_dates", len(d))
    need = ["rating", "tenor", "coupon"] + (["price"] if labeled else [])
    if [c for c in need if c not in d]:
        raise ValueError(f"missing required columns: {[c for c in need if c not in d]}")
    for c in ["sector", "issue_size_cr", "days_since_trade", "gsec_yield", "freq"] + ([] if labeled else ["price"]):
        if c not in d and (c != "price"):
            d[c] = np.nan
            rep.add(f"column_absent_{c}_set_missing", len(d))

    why = pd.Series(None, index=d.index, dtype=object)

    def reject(mask, reason):
        m = mask & why.isna()
        why[m] = reason

    for c in ["tenor", "coupon", "issue_size_cr", "days_since_trade", "gsec_yield"] + (["price"] if "price" in d else []):
        d[c] = _num(d[c], rep, c)

    r = d["rating"].map(normalize_rating)
    changed = r.notna() & (r != d["rating"].astype(str))
    rep.add("rating_text_normalised", changed.sum())
    d["rating"] = r
    reject(~d["rating"].isin(RATINGS), "unsupported_or_missing_rating")

    s = d["sector"].map(normalize_sector)
    rep.add("sector_unrecognised_set_missing", (s.isna() & d["sector"].notna()).sum())
    rep.add("sector_text_normalised", (s.notna() & (s != d["sector"])).sum())
    d["sector"] = s

    d["coupon"] = _to_decimal(d["coupon"], rep, "coupon")
    d["gsec_yield"] = _to_decimal(d["gsec_yield"], rep, "gsec_yield")

    reject(~(d["tenor"] > 0) | (d["tenor"] > LIMITS["tenor_max"]), "invalid_tenor")
    reject(~d["coupon"].between(0, LIMITS["coupon_max"]), "invalid_coupon")

    bad_size = d["issue_size_cr"] <= 0
    rep.add("issue_size_nonpositive_set_missing", bad_size.sum())
    d.loc[bad_size, "issue_size_cr"] = np.nan
    bad_days = d["days_since_trade"] < 0
    rep.add("days_since_trade_negative_set_missing", bad_days.sum())
    d.loc[bad_days, "days_since_trade"] = np.nan

    f = d["freq"].map(lambda v: FREQ_WORDS.get(str(v).strip().lower(), v))
    f = pd.to_numeric(f, errors="coerce")
    bad_f = ~f.isin(SUPPORTED_FREQ)
    rep.add("freq_defaulted_to_annual", bad_f.sum())
    d["freq"] = f.where(~bad_f, DEFAULT_FREQ).astype(int)

    g_bad = ~d["gsec_yield"].between(0.0001, 0.30) & ~why.notna()
    rep.add("gsec_filled_from_default_curve", g_bad.sum())
    if g_bad.any():
        d.loc[g_bad, "gsec_yield"] = curve(d.loc[g_bad, "tenor"].to_numpy())

    if labeled:
        reject(~(d["price"] > LIMITS["price_min"]) | (d["price"] >= LIMITS["price_max"]), "invalid_price")
        ok = why.isna()
        if ok.any():
            sp = spread_from_price(d.loc[ok, "price"], d.loc[ok, "gsec_yield"], d.loc[ok, "coupon"],
                                   d.loc[ok, "tenor"], d.loc[ok, "freq"])
            bad = pd.Series((sp < LIMITS["spread_min_bps"]) | (sp > LIMITS["spread_max_bps"]), index=d.index[ok])
            reject(bad.reindex(d.index, fill_value=False), "implausible_implied_spread")

    keys = [c for c in ["isin", "trade_date", "rating", "sector", "tenor", "coupon", "price",
                        "issue_size_cr", "days_since_trade"] if c in d]
    reject(d.duplicated(subset=keys, keep="first") & why.isna(), "duplicate_row")

    rep.rejected = pd.DataFrame({"source_row": d.loc[why.notna(), "source_row"].to_numpy(),
                                 "reason": why[why.notna()].to_numpy()})
    out = d[why.isna()].reset_index(drop=True)
    rep.rows_out = len(out)
    return out, rep


def trim_label_outliers(train: pd.DataFrame, k: float = 8.0) -> tuple[pd.DataFrame, int]:
    """Drop gross label errors from TRAIN only: |residual to its rating x tenor bucket
    median| more than k robust sigmas (MAD). k=8 leaves honest heavy tails alone."""
    from .models import TENOR_BINS, observed_spread_bps
    y = pd.Series(observed_spread_bps(train), index=train.index)
    cell = [train["rating"], pd.cut(train["tenor"], TENOR_BINS, labels=False)]
    r = y - y.groupby(cell).transform("median")
    mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    keep = (np.abs(r - np.median(r)) <= k * max(mad, 1e-9)).to_numpy()
    return train[keep], int((~keep).sum())
