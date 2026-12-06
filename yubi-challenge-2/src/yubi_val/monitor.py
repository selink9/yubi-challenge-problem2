"""Calibration drift alarm.

Conformal intervals are honest only while new bonds behave like the calibration
bonds. When the market moves (spreads widen, noise rises) coverage silently drops.
This module checks recent bonds whose true prices are now known and says so:

  OK / WARN / RECALIBRATE / INSUFFICIENT_DATA

  * binomial test : is real coverage significantly BELOW the promised level?
  * KS test       : did the distribution of model errors change at all?
The fix is cheap: `valuer.recalibrate(recent)` recomputes the interval widths from
fresh data without retraining any model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .conformal import ConformalValuer
from .data import generate_bonds
from .evaluation import coverage, mean_width
from .models import split_frame


@dataclass
class DriftStatus:
    level: str
    n: int
    coverage: float
    promised: float
    p_low_coverage: float
    p_error_shift: float

    def message(self) -> str:
        return (f"{self.level}: coverage {self.coverage:.1%} vs promised {self.promised:.0%} on {self.n} recent bonds "
                f"(low-coverage p={self.p_low_coverage:.4f}, error-shift p={self.p_error_shift:.4f})")


def check_drift(valuer: ConformalValuer, recent: pd.DataFrame, alpha: float | None = None,
                min_n: int = 100) -> DriftStatus:
    alpha = valuer.alpha if alpha is None else alpha
    n = len(recent)
    iv = valuer.predict(recent, alpha=alpha)
    hits = int(((recent["price"] >= iv["price_lo"]) & (recent["price"] <= iv["price_hi"])).sum())
    cov = hits / max(n, 1)
    if n < min_n:
        return DriftStatus("INSUFFICIENT_DATA", n, cov, 1 - alpha, 1.0, 1.0)
    p_low = float(stats.binomtest(hits, n, 1 - alpha, alternative="less").pvalue)
    p_shift = float(stats.ks_2samp(valuer.cal_scores_, valuer.scores(recent)).pvalue)
    level = "RECALIBRATE" if p_low < 0.001 else "WARN" if (p_low < 0.05 or p_shift < 0.01) else "OK"
    return DriftStatus(level, n, cov, 1 - alpha, p_low, p_shift)


def drift_demo(seed: int = 21, n: int = 3000) -> pd.DataFrame:
    """Normal market -> stress regime (+60 bp spreads, 1.7x noise) -> cheap recalibration."""
    tr, cal, te = split_frame(generate_bonds(n, seed))
    cv = ConformalValuer(0.10).fit(tr, cal)
    stress = generate_bonds(1500, seed + 1, spread_shift_bps=60.0, noise_mult=1.7)
    s_fit, s_test = stress.iloc[:500], stress.iloc[500:]
    rows = []

    def row(stage, data):
        st, iv = check_drift(cv, data), cv.predict(data)
        rows.append({"stage": stage, "status": st.level, "coverage": round(st.coverage, 3),
                     "mean_width": round(mean_width(iv), 2), "bonds_checked": st.n})

    row("normal market (as calibrated)", te)
    row("stress regime, old calibration", s_test)
    cv.recalibrate(s_fit)                                  # 500 fresh labelled bonds, no retraining
    row("stress regime, after recalibration", s_test)
    return pd.DataFrame(rows)
