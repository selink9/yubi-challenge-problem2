import numpy as np
import pandas as pd
import pytest

from yubi_val.analysis import profile
from yubi_val.cli import fit_and_score, main
from yubi_val.data import generate_bonds
from yubi_val.messy import messify, run_robustness
from yubi_val.models import observed_spread_bps, split_frame
from yubi_val.preprocess import clean, normalize_rating, normalize_sector, trim_label_outliers


@pytest.mark.parametrize("raw,exp", [
    ("AA+", "AA+"), ("CRISIL AA+ (CE)", "AA+"), ("[ICRA]AA-", "AA-"), ("IND A/Stable", "A"),
    ("aa +", "AA+"), ("BBB-", "BBB-"), ("A1+", None), ("D", None), ("NR", None), (np.nan, None)])
def test_rating_normalisation(raw, exp):
    assert normalize_rating(raw) == exp


def test_sector_normalisation():
    assert normalize_sector("Realty") == "Real Estate" and normalize_sector("banks") == "Banking"
    assert normalize_sector("Misc") is None


def test_messy_export_is_cleaned_with_audit_trail():
    raw = messify(generate_bonds(2000, 3), 3)
    out, rep = clean(raw)
    assert rep.rows_in == len(raw) and rep.rows_out == len(out) == len(raw) - len(rep.rejected)
    assert out["coupon"].between(0, 0.4).all() and out["gsec_yield"].between(0.0001, 0.3).all()
    assert out["rating"].isin(["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB"]).all()
    assert (out["tenor"] > 0).all() and out["price"].between(10, 300).all()
    assert not out.duplicated(["rating", "tenor", "coupon", "price"]).any()
    assert {"duplicate_row", "invalid_price", "invalid_tenor"} <= set(rep.reject_counts)
    assert rep.steps["coupon_percent_to_decimal"] > 1000          # unit fix is counted, not silent


def test_clean_is_idempotent_on_clean_data():
    c1, _ = clean(generate_bonds(500, 1))
    c2, rep2 = clean(c1)
    assert rep2.steps == {} and len(rep2.rejected) == 0
    cols = ["rating", "sector", "tenor", "coupon", "price", "gsec_yield", "freq"]
    pd.testing.assert_frame_equal(c1[cols], c2[cols], check_dtype=False)


def test_tenor_from_dates_and_curve_fill_and_unlabeled():
    q = pd.DataFrame({"Credit Rating": ["AA"], "Coupon": [9.0], "Trade Date": ["01-12-2026"],
                      "Maturity Date": ["01-12-2031"]})
    out, rep = clean(q, labeled=False)
    assert out["tenor"].iloc[0] == pytest.approx(5.0, abs=0.02)
    assert rep.steps["gsec_filled_from_default_curve"] == 1 and out["freq"].iloc[0] == 1


def test_missing_required_column_raises_clear_error():
    with pytest.raises(ValueError, match="coupon"):
        clean(pd.DataFrame({"rating": ["AA"], "tenor": [3.0], "price": [100.0]}))


def test_rejections_carry_source_row_and_reason():
    df = generate_bonds(50, 0)
    df.loc[3, "tenor"] = -1.0
    df.loc[7, "price"] = 5000.0
    _, rep = clean(df)
    got = dict(zip(rep.rejected["source_row"], rep.rejected["reason"]))
    assert got[3] == "invalid_tenor" and got[7] == "invalid_price"


def test_outlier_trim_removes_planted_errors_but_spares_honest_tails():
    tr, _, _ = split_frame(generate_bonds(3000, 9))
    _, n_clean = trim_label_outliers(tr)
    assert n_clean / len(tr) < 0.01
    bad = tr.copy()
    idx = bad.index[:20]
    bad.loc[idx, "price"] = bad.loc[idx, "price"] + np.where(np.arange(20) % 2, 20.0, -20.0)
    kept, n = trim_label_outliers(bad)
    assert n >= 15 and len(set(idx) & set(kept.index)) <= 5


def test_profile_has_expected_blocks():
    df, _ = clean(generate_bonds(800, 2))
    p = profile(df)
    assert p["n_rows"] == len(df) and "AAA" in p["spread_by_rating"]
    assert p["spearman_with_spread"]["rating_ord"] > 0.8        # rating drives spread


def test_cleaning_pays_off_end_to_end():
    r = run_robustness(n=3000, seed=5).set_index("pipeline")
    ceil, full, mini = (r.loc[k, "MAE_spread_bps"] for k in r.index)
    assert full < 1.25 * ceil           # cleaned messy data ~ as good as perfect data
    assert mini > 3 * full               # skipping validity rules is far worse


def test_report_is_generated(tmp_path):
    raw = tmp_path / "raw.csv"
    main(["generate", "--n", "1500", "--seed", "4", "--messy", "--out", str(raw)])
    out = tmp_path / "r.html"
    main(["report", "--input", str(raw), "--out", str(out), "--valuations", str(tmp_path / "v.csv"),
          "--skip-robustness"])
    h = out.read_text(encoding="utf-8")
    for s in ("Pipeline flow", "Data cleaning audit", "Calibration curve", "Sample valuations"):
        assert s in h
    assert h.count("<svg") >= 5 and "nan" not in h.lower().replace("nan ", "")
    v = pd.read_csv(tmp_path / "v.csv")
    assert {"price", "price_lo", "price_hi", "low_confidence", "flag_reason"} <= set(v.columns)


def test_report_models_are_fit_on_trimmed_data_so_comparison_is_fair():
    df, _ = clean(messify(generate_bonds(3000, 7), 7))
    tr, cal, te = split_frame(df)
    _, m = fit_and_score(tr, cal, te, 0.10)
    b, g = m.set_index("model").loc["baseline"], m.set_index("model").loc["lightgbm"]
    assert g["MedAE_spread_bps"] < 0.85 * b["MedAE_spread_bps"]       # robust metric: clear win
    assert g["MAE_spread_bps"] < b["MAE_spread_bps"]
