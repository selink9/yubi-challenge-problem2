import numpy as np
import pandas as pd
import pytest

from yubi_val.bond import clean_price, yield_from_price
from yubi_val.data import generate_bonds, validate_schema


def test_par_bond_prices_at_par_on_coupon_date():
    # coupon == yield, tenor on a coupon date -> clean price == 100 (semi-annual)
    p = clean_price(0.08, 0.08, 5.0, 2)
    assert p == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_closed_form():
    p = clean_price(0.07, 0.0, 3.0, 1)
    assert p == pytest.approx(100 / 1.07 ** 3, rel=1e-12)


def test_price_decreases_in_yield():
    ys = np.linspace(0.04, 0.2, 30)
    p = clean_price(ys, 0.09, 4.3, 2)
    assert np.all(np.diff(p) < 0)


@pytest.mark.parametrize("tenor", [0.5, 1.0, 2.37, 7.81, 10.0])
@pytest.mark.parametrize("freq", [1, 2])
def test_price_yield_roundtrip(tenor, freq):
    y = np.array([0.03, 0.08, 0.15, 0.30])
    p = clean_price(y, 0.09, tenor, freq)
    y2 = yield_from_price(p, 0.09, tenor, freq)
    assert np.allclose(y, y2, atol=1e-9)


def test_invalid_tenor_rejected():
    with pytest.raises(ValueError):
        clean_price(0.08, 0.08, 0.0, 2)


def test_generator_deterministic_and_seed_sensitive():
    a, b, c = generate_bonds(500, 1), generate_bonds(500, 1), generate_bonds(500, 2)
    pd.testing.assert_frame_equal(a, b)
    assert not a["price"].equals(c["price"])


def test_generated_data_is_sane():
    df = generate_bonds(2000, 3)
    validate_schema(df)
    assert df["price"].between(40, 160).all()
    assert (df["true_spread_bps"] >= 5).all()
    # worse ratings carry wider spreads on average
    m = df.groupby("rating")["true_spread_bps"].mean()
    assert m["AAA"] < m["A"] < m["BBB"]


def test_schema_validation_catches_missing_column():
    df = generate_bonds(10, 0).drop(columns=["coupon"])
    with pytest.raises(ValueError):
        validate_schema(df)
