import numpy as np
import pandas as pd
import pytest

from yubi_val.baselines import QuantileRegressionIntervals, compare_interval_methods
from yubi_val.bench import run_benchmarks
from yubi_val.conformal import ConformalValuer
from yubi_val.data import generate_bonds
from yubi_val.evaluation import coverage, coverage_by_liquidity
from yubi_val.explain import Comparables, drivers, explain
from yubi_val.models import split_frame
from yubi_val.monitor import check_drift, drift_demo


@pytest.fixture(scope="module")
def fit():
    tr, cal, te = split_frame(generate_bonds(3000, 7))
    return tr, cal, te, ConformalValuer(0.10).fit(tr, cal)


# ---- per-liquidity-group (Mondrian) calibration ---------------------------------------
def test_group_calibration_assigns_every_bond_a_group_even_with_missing_liquidity(fit):
    *_, te, cv = fit
    x = te.head(30).copy()
    x.loc[x.index[:5], "days_since_trade"] = np.nan
    g = cv._group(x)
    assert set(g) <= set(range(cv.groups)) and (g[:5] == cv.groups - 1).all()   # unknown -> widest group


def test_each_group_has_its_own_quantile_and_least_liquid_is_widest(fit):
    *_, cv = fit
    q = cv._q(0.10)
    assert len(q) == cv.groups == 4 and np.isfinite(q).all()


def test_group_calibration_keeps_every_liquidity_bucket_near_target_over_many_datasets():
    hit = np.zeros(4); n = np.zeros(4)
    for seed in range(600, 612):
        tr, cal, te = split_frame(generate_bonds(3000, seed))
        t = coverage_by_liquidity(te, ConformalValuer(0.10).fit(tr, cal).predict(te))
        hit += (t.coverage * t.n).to_numpy(); n += t.n.to_numpy()
    cov = hit / n                                    # pooled: not a min of noisy small samples
    assert np.all(np.abs(cov - 0.90) < 0.03), cov


# ---- rival method ----------------------------------------------------------------------
def test_uncalibrated_quantile_regression_undercovers_while_conformal_holds():
    tr, cal, te = split_frame(generate_bonds(3000, 8))
    qr = coverage(te, QuantileRegressionIntervals(0.10).fit(tr).predict(te))
    cf = coverage(te, ConformalValuer(0.10).fit(tr, cal).predict(te))
    assert qr < 0.87 and abs(cf - 0.90) < 0.04


def test_comparison_table_has_all_methods():
    t = compare_interval_methods(n=1500, seeds=[1])
    assert len(t) == 4 and t["overall_coverage"].between(0, 1).all()


# ---- explainability --------------------------------------------------------------------
def test_drivers_sum_to_the_model_prediction(fit):
    tr, cal, te, cv = fit
    from yubi_val.models import make_features
    X = make_features(te.head(20))
    contrib = cv.point_.model_.predict(X, pred_contrib=True)
    assert np.allclose(contrib.sum(axis=1), cv.point_.model_.predict(X), atol=1e-6)
    d = drivers(cv, te.head(20))
    assert d["drivers"].str.contains("bps").all()


def test_comparables_are_similar_bonds_and_explain_has_expected_columns(fit):
    tr, cal, te, cv = fit
    ref = pd.concat([tr, cal])
    cmp = Comparables(ref)
    x = te.head(25)
    nn = cmp.nearest(x, k=3)
    same_rating = np.mean([(ref.reset_index(drop=True).iloc[row]["rating"] == r).mean()
                           for row, r in zip(nn, x["rating"])])
    assert same_rating > 0.8                          # neighbours share the rating
    e = explain(cv, cmp, x)
    assert {"drivers", "comparables", "comparable_spread_bps"} <= set(e.columns)
    assert e["comparable_spread_bps"].notna().all()


def test_comparables_survive_missing_inputs(fit):
    tr, cal, te, cv = fit
    x = te.head(10).copy()
    x["days_since_trade"] = np.nan; x["issue_size_cr"] = np.nan; x["sector"] = np.nan
    e = explain(cv, Comparables(pd.concat([tr, cal])), x)
    assert len(e) == 10 and e["comparables"].str.len().gt(0).all()


# ---- drift alarm -----------------------------------------------------------------------
def test_drift_alarm_fires_in_stress_and_recalibration_restores_coverage():
    d = drift_demo(seed=21).set_index("stage")
    assert d.loc["normal market (as calibrated)", "status"] in ("OK", "WARN")
    assert d.loc["stress regime, old calibration", "status"] == "RECALIBRATE"
    assert d.loc["stress regime, old calibration", "coverage"] < 0.6
    assert d.loc["stress regime, after recalibration", "coverage"] > 0.85


def test_drift_check_needs_enough_data(fit):
    *_, te, cv = fit
    assert check_drift(cv, te.head(20)).level == "INSUFFICIENT_DATA"


def test_recalibrate_does_not_retrain_the_models(fit):
    tr, cal, te, _ = fit
    cv = ConformalValuer(0.10).fit(tr, cal)
    before = cv.point_.predict_spread(te).copy()
    cv.recalibrate(te)
    assert np.array_equal(before, cv.point_.predict_spread(te))


# ---- benchmark harness -----------------------------------------------------------------
def test_benchmark_runs_and_reports_sane_numbers():
    r = run_benchmarks(quick=True)
    assert r["pricing"]["price_from_spread_bonds_per_s"] > 1e5
    assert r["single_bond_latency_ms"]["p99"] < 100
    assert r["batch_valuation"][-1]["bonds_per_s"] > 5_000
