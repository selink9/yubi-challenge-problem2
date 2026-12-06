import numpy as np
import pandas as pd
import pytest

from yubi_val.conformal import ConformalValuer, conformal_quantile
from yubi_val.data import generate_bonds
from yubi_val.evaluation import coverage, coverage_by_liquidity, mean_width
from yubi_val.models import split_frame


@pytest.fixture(scope="module")
def setup():
    df = generate_bonds(3000, 7)
    tr, cal, te = split_frame(df)
    return tr, cal, te, ConformalValuer(alpha=0.10).fit(tr, cal)


def test_quantile_finite_sample_index():
    s = np.arange(1.0, 100.0)              # n = 99 scores 1..99
    assert conformal_quantile(s, 0.10) == 90.0   # ceil(100*0.9) = 90th smallest


def test_quantile_rejects_tiny_calibration_set_and_bad_alpha():
    with pytest.raises(ValueError):
        conformal_quantile(np.arange(5.0), 0.01)
    with pytest.raises(ValueError):
        conformal_quantile(np.arange(100.0), 1.5)


def test_marginal_coverage_on_heldout(setup):
    *_, te, cv = setup
    assert abs(coverage(te, cv.predict(te)) - 0.90) < 0.04


def test_coverage_holds_on_average_over_many_datasets():
    """Guarantee is marginal over data draws: average over 12 independent datasets."""
    covs = []
    for seed in range(100, 112):
        tr, cal, te = split_frame(generate_bonds(2400, seed))
        covs.append(coverage(te, ConformalValuer(0.10).fit(tr, cal).predict(te)))
    assert np.mean(covs) >= 0.90 - 0.01      # finite-sample guarantee: >= 1 - alpha
    assert np.mean(covs) <= 0.90 + 0.03      # and not wastefully conservative


def test_calibration_across_confidence_levels(setup):
    *_, te, cv = setup
    for lv in (0.5, 0.7, 0.8, 0.9, 0.95):
        assert abs(coverage(te, cv.predict(te, alpha=1 - lv)) - lv) < 0.05


def test_interval_ordering_invariant(setup):
    *_, te, cv = setup
    iv = cv.predict(te)
    assert (iv["price_lo"] <= iv["price"]).all() and (iv["price"] <= iv["price_hi"]).all()
    assert (iv["spread_lo"] <= iv["spread_bps"]).all() and (iv["spread_bps"] <= iv["spread_hi"]).all()
    assert (iv["price_lo"] > 0).all()


def test_smaller_alpha_gives_wider_intervals(setup):
    *_, te, cv = setup
    w = [mean_width(cv.predict(te, alpha=a)) for a in (0.2, 0.1, 0.05)]
    assert w[0] < w[1] < w[2]


def test_illiquid_bonds_get_wider_intervals(setup):
    *_, te, cv = setup
    t = coverage_by_liquidity(te, cv.predict(te))
    assert t["mean_width"].iloc[-1] > t["mean_width"].iloc[0] * 1.3


def test_adaptive_improves_worst_bucket_coverage_vs_constant_width():
    tr, cal, te = split_frame(generate_bonds(4000, 11))
    c_const = coverage_by_liquidity(te, ConformalValuer(0.1, normalised=False, groups=1).fit(tr, cal).predict(te))
    c_adapt = coverage_by_liquidity(te, ConformalValuer(0.1, normalised=True, groups=1).fit(tr, cal).predict(te))
    spread_const = c_const["coverage"].max() - c_const["coverage"].min()
    spread_adapt = c_adapt["coverage"].max() - c_adapt["coverage"].min()
    assert spread_adapt < spread_const        # more uniform coverage across liquidity


def test_unseen_data_with_curve_shift(setup):
    *_, cv = setup
    new = generate_bonds(1500, 321, curve_shift=0.015)
    assert abs(coverage(new, cv.predict(new)) - 0.90) < 0.05


def test_missing_features_are_flagged_not_crashing(setup):
    *_, te, cv = setup
    x = te.head(40).copy()
    x.loc[x.index[:10], "days_since_trade"] = np.nan
    iv = cv.predict(x)
    assert np.isfinite(iv[["price", "price_lo", "price_hi"]].to_numpy()).all()
    assert iv["low_confidence"].iloc[:10].all()


def test_prediction_works_without_price_column_and_is_deterministic(setup):
    tr, cal, te, cv = setup
    q = te.drop(columns=["price", "true_spread_bps"]).head(30)
    a = cv.predict(q)
    b = ConformalValuer(0.10).fit(tr, cal).predict(q)
    pd.testing.assert_frame_equal(a, b)
