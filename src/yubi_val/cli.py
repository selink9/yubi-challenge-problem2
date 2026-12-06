"""Command line interface."""
from __future__ import annotations

import argparse
import os

import pandas as pd

from .analysis import profile
from .baselines import compare_interval_methods
from .bench import run_benchmarks, to_markdown
from .explain import Comparables, explain
from .monitor import drift_demo
from .conformal import ConformalValuer
from .data import generate_bonds
from .evaluation import calibration_curve, coverage, coverage_by_liquidity, flag_quality, mean_width
from .messy import messify, run_robustness
from .models import BucketBaseline, SpreadGBM, point_metrics, split_frame
from .preprocess import clean, trim_label_outliers
from .report import build_report


def _mk(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def cmd_generate(a) -> None:
    df = generate_bonds(a.n, a.seed)
    if a.messy:
        df = messify(df, a.seed)
    _mk(a.out)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} rows to {a.out}" + (" (deliberately messy raw export)" if a.messy else ""))


def cmd_clean(a) -> None:
    out, rep = clean(pd.read_csv(a.input), labeled=not a.unlabeled)
    _mk(a.out)
    out.to_csv(a.out, index=False)
    rep.rejected.to_csv(a.out.replace(".csv", "_rejected.csv"), index=False)
    print(rep.summary())


def fit_and_score(train, cal, test, alpha: float):
    """Fit everything on the SAME (outlier-trimmed) training rows, so the model table is fair."""
    cv = ConformalValuer(alpha=alpha).fit(train, cal)
    base = BucketBaseline().fit(trim_label_outliers(train)[0])
    metrics = pd.DataFrame([point_metrics(base, test), point_metrics(cv.point_, test)])
    return cv, metrics


def cmd_report(a) -> None:
    raw = pd.read_csv(a.input)
    df, rep = clean(raw, labeled=True)
    print(rep.summary())
    prof = profile(df)
    train, cal, test = split_frame(df)
    cv, metrics = fit_and_score(train, cal, test, 1 - a.confidence)
    iv = cv.predict(test)
    ex = explain(cv, Comparables(pd.concat([train, cal])), test)
    val = pd.concat([test[["source_row", "rating", "sector", "tenor", "coupon"]],
                     iv.drop(columns=["confidence_level"]).round(4), ex,
                     test[["price"]].rename(columns={"price": "obs_price"})], axis=1)
    _mk(a.valuations)
    val.to_csv(a.valuations, index=False)
    ctx = {"cleaning": rep, "profile": prof, "metrics": metrics, "n_trimmed": cv.n_trimmed_,
           "conformal": {"coverage": coverage(test, iv), "width": mean_width(iv), "confidence": a.confidence},
           "calib": calibration_curve(cv, test), "by_liq": coverage_by_liquidity(test, iv),
           "flag": flag_quality(test, iv), "sample": val.head(12),
           "robust": None if a.skip_robustness else run_robustness(),
           "compare": None if a.skip_robustness else compare_interval_methods(alpha=1 - a.confidence),
           "drift": None if a.skip_robustness else drift_demo(),
           "bench": None if a.skip_robustness else run_benchmarks(quick=True),
           "data_note": f"{rep.rows_in:,} raw rows &rarr; {rep.rows_out:,} cleaned; evaluated on {len(test):,} held-out bonds"}
    _mk(a.out)
    open(a.out, "w", encoding="utf-8").write(build_report(ctx))
    print(metrics.round(3).to_string(index=False))
    print(f"coverage={ctx['conformal']['coverage']:.3f} width={ctx['conformal']['width']:.2f}")
    print(f"report -> {a.out}\nvaluations -> {a.valuations}")


def cmd_value(a) -> None:
    labeled, rep = clean(pd.read_csv(a.labeled), labeled=True)
    query, qrep = clean(pd.read_csv(a.query), labeled=False)
    train, cal, _ = split_frame(labeled, fracs=(0.6, 0.4, 0.0))
    cv = ConformalValuer(alpha=1 - a.confidence).fit(train, cal)
    ref = pd.concat([train, cal])
    out = pd.concat([query, cv.predict(query), explain(cv, Comparables(ref), query)], axis=1)
    _mk(a.out)
    out.to_csv(a.out, index=False)
    qrep.rejected.to_csv(a.out.replace(".csv", "_rejected.csv"), index=False)
    print(f"valued {len(out)} bonds at {a.confidence:.0%} confidence -> {a.out}; "
          f"{len(qrep.rejected)} query rows rejected (see *_rejected.csv)")


def cmd_evaluate(a) -> None:
    df = generate_bonds(a.n, a.seed)
    train, cal, test = split_frame(df)
    print(pd.DataFrame([point_metrics(m.fit(train), test) for m in (BucketBaseline(), SpreadGBM())]).round(3).to_string(index=False))
    cv = ConformalValuer(0.10).fit(train, cal)
    iv = cv.predict(test)
    print(f"90% coverage={coverage(test, iv):.3f} width={mean_width(iv):.2f}")
    print(coverage_by_liquidity(test, iv).round(3).to_string(index=False))


def cmd_bench(a) -> None:
    md = to_markdown(run_benchmarks(quick=a.quick))
    _mk(a.out)
    open(a.out, "w", encoding="utf-8").write(md + "\n")
    print(md)


def cmd_drift(a) -> None:
    print(drift_demo(a.seed).to_string(index=False))


def cmd_compare(a) -> None:
    print(compare_interval_methods().to_string(index=False))


def cmd_robustness(a) -> None:
    print(run_robustness(a.n, a.seed).to_string(index=False))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="yubi_val")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.set_defaults(f=cmd_generate)
    g.add_argument("--n", type=int, default=3000); g.add_argument("--seed", type=int, default=7)
    g.add_argument("--messy", action="store_true"); g.add_argument("--out", default="data/sample_raw.csv")
    c = sub.add_parser("clean"); c.set_defaults(f=cmd_clean)
    c.add_argument("--input", required=True); c.add_argument("--out", default="data/clean.csv")
    c.add_argument("--unlabeled", action="store_true")
    r = sub.add_parser("report"); r.set_defaults(f=cmd_report)
    r.add_argument("--input", required=True); r.add_argument("--out", default="reports/report.html")
    r.add_argument("--valuations", default="reports/valuations.csv")
    r.add_argument("--confidence", type=float, default=0.90); r.add_argument("--skip-robustness", action="store_true", help="skip the slow comparison experiments")
    v = sub.add_parser("value", help="value unpriced bonds with calibrated intervals"); v.set_defaults(f=cmd_value)
    v.add_argument("--labeled", required=True); v.add_argument("--query", required=True)
    v.add_argument("--out", default="reports/query_valuations.csv"); v.add_argument("--confidence", type=float, default=0.90)
    e = sub.add_parser("evaluate"); e.set_defaults(f=cmd_evaluate)
    e.add_argument("--n", type=int, default=3000); e.add_argument("--seed", type=int, default=7)
    k = sub.add_parser("bench", help="latency / throughput / scaling"); k.set_defaults(f=cmd_bench)
    k.add_argument("--quick", action="store_true"); k.add_argument("--out", default="reports/benchmark.md")
    dd = sub.add_parser("drift-demo", help="stress regime + recalibration"); dd.set_defaults(f=cmd_drift)
    dd.add_argument("--seed", type=int, default=21)
    sub.add_parser("compare", help="conformal vs quantile regression").set_defaults(f=cmd_compare)
    b = sub.add_parser("robustness"); b.set_defaults(f=cmd_robustness)
    b.add_argument("--n", type=int, default=4000); b.add_argument("--seed", type=int, default=5)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
