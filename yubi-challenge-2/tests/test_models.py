import numpy as np
import pytest

from yubi_val.bond import price_from_spread, spread_from_price
from yubi_val.data import RATINGS, generate_bonds
from yubi_val.models import (BucketBaseline, SpreadGBM, observed_spread_bps,
                             point_metrics, predict_price, split_frame)


@pytest.fixture(scope="module")
def fitted():
    df = generate_bonds(3000, 7)
    tr, cal, te = split_frame(df)
    return tr, cal, te, BucketBaseline().fit(tr), SpreadGBM().fit(tr)


def test_spread_price_roundtrip():
    df = generate_bonds(300, 5)
    s = spread_from_price(df["price"], df["gsec_yield"], df["coupon"], df["tenor"], df["freq"])
    assert np.allclose(s, df["true_spread_bps"], atol=0.05)   # price rounded to 4 dp


def test_split_is_disjoint_and_complete():
    df = generate_bonds(1000, 1)
    tr, cal, te = split_frame(df)
    assert len(tr) + len(cal) + len(te) == len(df)
    assert not (set(tr.index) & set(cal.index) or set(tr.index) & set(te.index)
                or set(cal.index) & set(te.index))


def test_gbm_beats_baseline_out_of_sample(fitted):
    _, _, te, base, gbm = fitted
    mb, mg = point_metrics(base, te), point_metrics(gbm, te)
    assert mg["MAE_price"] < mb["MAE_price"]
    assert mg["MAE_spread_bps"] < mb["MAE_spread_bps"]


def test_generalises_to_new_seed_and_curve_shift(fitted):
    *_, gbm = fitted
    new = generate_bonds(1500, 999, curve_shift=0.01)   # unseen data, +100bp curve
    assert point_metrics(gbm, new)["MAE_spread_bps"] < 40


def test_monotone_in_rating(fitted):
    *_, gbm = fitted
    row = generate_bonds(1, 0).iloc[[0]]
    grid = row.loc[row.index.repeat(len(RATINGS))].reset_index(drop=True)
    grid["rating"] = RATINGS
    s = gbm.predict_spread(grid)
    assert np.all(np.diff(s) >= -1e-9)


def test_fit_is_deterministic(fitted):
    tr, _, te, _, gbm = fitted
    again = SpreadGBM().fit(tr)
    assert np.array_equal(gbm.predict_spread(te), again.predict_spread(te))


def test_missing_features_do_not_crash_and_prices_positive(fitted):
    _, _, te, base, gbm = fitted
    x = te.head(50).copy()
    x["days_since_trade"] = np.nan
    x["issue_size_cr"] = np.nan
    for m in (base, gbm):
        p = predict_price(m, x)
        assert np.isfinite(p).all() and (p > 0).all()


def test_baseline_falls_back_for_empty_cell():
    df = generate_bonds(400, 2)
    base = BucketBaseline().fit(df[df["rating"] != "BBB"])     # BBB never seen
    out = base.predict_spread(df[df["rating"] == "BBB"].head(5))
    assert np.isfinite(out).all()


def test_target_uses_observed_price_only():
    df = generate_bonds(50, 4).drop(columns=["true_spread_bps"])
    assert np.isfinite(observed_spread_bps(df)).all()
