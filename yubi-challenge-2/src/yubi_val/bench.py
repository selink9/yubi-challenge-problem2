"""Latency / throughput / scaling benchmarks (wall clock, single process, 1 thread)."""
from __future__ import annotations

import platform
import time

import numpy as np
import pandas as pd

from .bond import price_from_spread, spread_from_price
from .conformal import ConformalValuer
from .data import generate_bonds
from .models import split_frame


def _t(fn, repeat=3):
    best = np.inf
    for _ in range(repeat):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return best


def run_benchmarks(quick: bool = False, seed: int = 1) -> dict:
    out: dict = {"env": f"Python {platform.python_version()}, {platform.machine()}, 1 thread, seed {seed}"}
    big = generate_bonds(20_000 if quick else 100_000, seed)
    a = (big["gsec_yield"], big["true_spread_bps"], big["coupon"], big["tenor"], big["freq"])
    t_price = _t(lambda: price_from_spread(*a), 2)
    t_inv = _t(lambda: spread_from_price(big["price"], big["gsec_yield"], big["coupon"], big["tenor"], big["freq"]), 1)
    out["pricing"] = {"bonds": len(big), "price_from_spread_bonds_per_s": len(big) / t_price,
                      "spread_from_price_bonds_per_s": len(big) / t_inv}

    fit_rows = []
    for n in ([3_000, 15_000] if quick else [3_000, 10_000, 30_000]):
        tr, cal, _ = split_frame(generate_bonds(n, seed))
        t = time.perf_counter(); cv = ConformalValuer(0.10).fit(tr, cal); fit_rows.append(
            {"bonds_total": n, "fit_seconds": round(time.perf_counter() - t, 2)})
    out["fit"] = fit_rows

    one = big.iloc[[0]]
    lat = []
    for i in range(300):
        row = big.iloc[[i]]
        t = time.perf_counter(); cv.predict(row); lat.append((time.perf_counter() - t) * 1000)
    out["single_bond_latency_ms"] = {f"p{p}": round(float(np.percentile(lat, p)), 2) for p in (50, 95, 99)}

    batch = []
    for m in [1_000, 10_000, len(big)]:
        x = big.iloc[:m]
        s = _t(lambda: cv.predict(x), 1)
        batch.append({"batch": m, "seconds": round(s, 3), "bonds_per_s": int(m / s)})
    out["batch_valuation"] = batch
    return out


def to_markdown(r: dict) -> str:
    p = r["pricing"]
    md = [f"Environment: {r['env']}", "",
          f"**Bond maths** ({p['bonds']:,} bonds): price from spread {p['price_from_spread_bonds_per_s']:,.0f} bonds/s; "
          f"spread from price (80-step solver) {p['spread_from_price_bonds_per_s']:,.0f} bonds/s", "",
          "| bonds used to fit | fit time (s) |", "|---|---|"]
    md += [f"| {f['bonds_total']:,} | {f['fit_seconds']} |" for f in r["fit"]]
    L = r["single_bond_latency_ms"]
    md += ["", f"**Single-bond valuation latency:** p50 {L['p50']} ms, p95 {L['p95']} ms, p99 {L['p99']} ms", "",
           "| batch size | seconds | bonds/s |", "|---|---|---|"]
    md += [f"| {b['batch']:,} | {b['seconds']} | {b['bonds_per_s']:,} |" for b in r["batch_valuation"]]
    return "\n".join(md)
