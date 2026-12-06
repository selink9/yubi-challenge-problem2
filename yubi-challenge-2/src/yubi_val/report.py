"""Self-contained HTML report (inline SVG, no JS, no external assets)."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

CSS = """
:root{--bg:#fff;--fg:#1c2330;--mut:#5d6778;--card:#f4f6fa;--line:#dde2ea;--acc:#2f6fed;--ok:#1a8f5a;--bad:#d6453d;--warn:#c98a00}
@media(prefers-color-scheme:dark){:root{--bg:#12161d;--fg:#e8ecf3;--mut:#9aa5b8;--card:#1b212b;--line:#2b3441;--acc:#6b9bff;--ok:#43c489;--bad:#ff7a70;--warn:#e8b53a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:28px 20px 60px}h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}
.sub{color:var(--mut);margin:0 0 18px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.card b{display:block;font-size:24px}.card span{color:var(--mut);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:8px 0}th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--mut);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.step{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 11px;font-size:13px}.arrow{color:var(--mut)}
.badge{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--warn);color:var(--warn)}.ok{color:var(--ok)}.bad{color:var(--bad)}
svg text{fill:var(--mut);font-size:11px}.note{color:var(--mut);font-size:13px}
"""


def _t(x) -> str:
    return html.escape(str(x))


def table(df: pd.DataFrame, num_cols=()) -> str:
    h = "".join(f'<th class="{"n" if c in num_cols else ""}">{_t(c)}</th>' for c in df.columns)
    rows = "".join("<tr>" + "".join(
        f'<td class="{"n" if c in num_cols else ""}">{v}</td>' for c, v in zip(df.columns, r)) + "</tr>"
        for r in df.astype(object).to_numpy())
    return f'<div class="scroll"><table><tr>{h}</tr>{rows}</table></div>'


def svg_bars(labels, values, lo=None, hi=None, ymin=0.0, ymax=None, ref=None, fmt="{:.0f}",
             w=480, h=210, color="var(--acc)") -> str:
    ml, mb, mt = 40, 30, 12
    ymax = ymax if ymax is not None else max(list(hi if hi is not None else values)) * 1.1
    sy = lambda v: mt + (h - mt - mb) * (1 - (v - ymin) / (ymax - ymin))
    bw = (w - ml - 10) / len(values)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        out.append(f'<line x1="{ml}" x2="{w-8}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{ml-5}" y="{sy(v)+4:.1f}" text-anchor="end">{fmt.format(v)}</text>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        x = ml + i * bw + bw * 0.18
        out.append(f'<rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw*0.64:.1f}" height="{max(sy(ymin)-sy(v),0):.1f}" fill="{color}" rx="3"/>'
                   f'<text x="{x+bw*0.32:.1f}" y="{h-12}" text-anchor="middle">{_t(lab)}</text>')
        if lo is not None:
            cx = x + bw * 0.32
            out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{sy(lo[i]):.1f}" y2="{sy(hi[i]):.1f}" stroke="var(--fg)"/>')
    if ref is not None:
        out.append(f'<line x1="{ml}" x2="{w-8}" y1="{sy(ref):.1f}" y2="{sy(ref):.1f}" stroke="var(--ok)" stroke-dasharray="5 4"/>')
    return "".join(out) + "</svg>"


def svg_calibration(nominal, empirical, w=360, h=300) -> str:
    m = 38
    lo_, hi_ = 0.4, 1.0
    sx = lambda v: m + (w - m - 10) * (v - lo_) / (hi_ - lo_)
    sy = lambda v: h - m - (h - m - 10) * (v - lo_) / (hi_ - lo_)
    pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(nominal, empirical))
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for v in (0.4, 0.6, 0.8, 1.0):
        out.append(f'<line x1="{m}" x2="{w-10}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{m-5}" y="{sy(v)+4:.1f}" text-anchor="end">{v:.1f}</text>'
                   f'<text x="{sx(v):.1f}" y="{h-m+14}" text-anchor="middle">{v:.1f}</text>')
    out.append(f'<line x1="{sx(lo_)}" y1="{sy(lo_)}" x2="{sx(hi_)}" y2="{sy(hi_)}" stroke="var(--mut)" stroke-dasharray="5 4"/>'
               f'<polyline points="{pts}" fill="none" stroke="var(--acc)" stroke-width="2.5"/>')
    out += [f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="4" fill="var(--acc)"/>' for a, b in zip(nominal, empirical)]
    out.append(f'<text x="{w/2}" y="{h-4}" text-anchor="middle">nominal confidence</text>'
               f'<text x="12" y="{h/2}" transform="rotate(-90 12 {h/2})" text-anchor="middle">empirical coverage</text></svg>')
    return "".join(out)


def mini_interval(lo, est, hi, obs, w=210, h=22) -> str:
    pad = 0.35 * (hi - lo) + 1e-6
    a, b = min(lo, obs) - pad, max(hi, obs) + pad
    sx = lambda v: 4 + (w - 8) * (v - a) / (b - a)
    inside = lo <= obs <= hi
    c = "var(--ok)" if inside else "var(--bad)"
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}"><line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="11" y2="11" '
            f'stroke="var(--acc)" stroke-width="6" stroke-linecap="round" opacity=".45"/>'
            f'<line x1="{sx(est):.1f}" x2="{sx(est):.1f}" y1="3" y2="19" stroke="var(--acc)" stroke-width="2.5"/>'
            f'<circle cx="{sx(obs):.1f}" cy="11" r="4.5" fill="{c}"/></svg>')


def build_report(ctx: dict) -> str:
    rep, prof, m, cv = ctx["cleaning"], ctx["profile"], ctx["metrics"], ctx["conformal"]
    cards = [(f"{rep.rows_out:,} / {rep.rows_in:,}", "rows kept after cleaning"),
             (f'{m.loc[m.model == "lightgbm", "MedAE_price"].iloc[0]:.2f}', "median error, price pts per 100 (held-out)"),
             (f'{cv["coverage"]*100:.1f}%', f'{cv["confidence"]*100:.0f}% interval: actual coverage'),
             (f'{cv["width"]:.2f}', "mean interval width (price pts)")]
    p = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Illiquid bond valuation report</title><style>{CSS}</style></head><body><main>",
         "<h1>Illiquid Bond Valuation &amp; Uncertainty Report</h1>",
         f'<p class="sub">Yubi Problem 2 &middot; {ctx["data_note"]}</p>',
         '<div class="cards">' + "".join(f'<div class="card"><b>{_t(a)}</b><span>{_t(b)}</span></div>' for a, b in cards) + "</div>"]

    p.append("<h2>1. Pipeline flow</h2><div class='flow'>" + "<span class='arrow'>&rarr;</span>".join(
        f"<span class='step'>{s}</span>" for s in [
            "Raw CSV", "<b>Clean &amp; validate</b>", "<b>Profile (EDA)</b>", "Split train / calibration / test",
            "Spread model (LightGBM)", "Difficulty model", "Conformal calibration per liquidity group",
            "Price + interval + flag", "Why-this-price + comparables", "Drift alarm", "Report &amp; CSV"]) + "</div>")

    p.append("<h2>2. Data cleaning audit</h2><p class='note'>Every change is counted. Hard-invalid rows are rejected with a reason, never silently dropped. "
             "Statistical outlier trimming touches the training split only.</p>")
    fx = pd.DataFrame([{"type": "fixed", "rule": k, "rows": v} for k, v in rep.steps.items()] +
                      [{"type": "rejected", "rule": k, "rows": v} for k, v in rep.reject_counts.items()] +
                      [{"type": "trimmed (train only)", "rule": "gross label outliers (8 MAD)", "rows": ctx["n_trimmed"]}])
    p.append(table(fx, num_cols=("rows",)))

    p.append("<h2>3. Data analysis</h2><div class='grid2'><div><b>Credit spread by rating</b> <span class='note'>(median bps, whiskers p10-p90)</span>")
    sb = pd.DataFrame(prof["spread_by_rating"]).T
    p.append(svg_bars(list(sb.index), sb["median"].tolist(), sb["p10"].tolist(), sb["p90"].tolist(),
                      ymax=float(sb["p90"].max() * 1.1)))
    p.append("</div><div><b>Missing values after cleaning</b>" + table(
        pd.DataFrame({"column": list(prof["missing_pct"]), "missing %": list(prof["missing_pct"].values())}),
        num_cols=("missing %",)) + "<b>Rank correlation with spread</b>" + table(
        pd.DataFrame({"feature": list(prof["spearman_with_spread"]), "Spearman": list(prof["spearman_with_spread"].values())}),
        num_cols=("Spearman",)) + f"<p class='note'>{prof['stale_over_90d_pct']}% of bonds last traded more than 90 days ago.</p></div></div>")

    p.append("<h2>4. Model accuracy (held-out bonds)</h2>" + table(m.round(3), num_cols=tuple(m.columns[1:])) +
             "<p class='note'>Both models predict credit spread; price follows from exact bond maths. Baseline = median spread by rating x tenor bucket. "
             "Test labels come from the same raw export, so they can still hold a few bad quotes no rule can detect. These inflate the mean errors (MAE, RMSE) but barely move the median errors (MedAE), "
             "so judge the models by MedAE here. On perfectly clean data the mean spread error is about 18 bps (the noise floor).</p>")

    p.append(f"<h2>5. Is the confidence honest?</h2><div class='grid2'><div><b>Calibration curve</b> "
             f"<span class='note'>(on the dashed line = perfectly honest)</span>{svg_calibration(ctx['calib'].nominal, ctx['calib'].empirical)}</div>"
             f"<div><b>Coverage by liquidity quartile</b> <span class='note'>(Q1 liquid &rarr; Q4 illiquid; dashed = target)</span>"
             f"{svg_bars(list(ctx['by_liq'].bucket), ctx['by_liq'].coverage.tolist(), ymin=0.7, ymax=1.0, ref=cv['confidence'], fmt='{:.2f}')}"
             f"<b>Interval width by quartile</b>{svg_bars(list(ctx['by_liq'].bucket), ctx['by_liq'].mean_width.tolist(), fmt='{:.1f}', color='var(--warn)')}"
             f"</div></div>")
    fq = ctx["flag"]
    p.append(f"<p class='note'>Low-confidence flag: marks {fq['flag_rate']*100:.0f}% of bonds; of the {fq['bad_rate']*100:.1f}% of bonds whose point price is "
             f"off by more than 2 points, it catches {fq['recall']*100:.0f}% (precision {fq['precision']*100:.0f}%, "
             f"{fq['precision']/max(fq['bad_rate'],1e-9):.1f}x better than random).</p>")

    if ctx.get("compare") is not None:
        c = ctx["compare"].copy()
        c.columns = ["Interval method", "Overall coverage", "Least-liquid-quarter coverage", "Mean width"]
        p.append("<h2>6. Versus a standard method</h2><p class='note'>All four claim 90%. Pooled over several independent datasets "
                 "so group numbers are not small-sample noise. Plain quantile regression is the common alternative: nothing checks its promise.</p>"
                 + table(c, num_cols=tuple(c.columns[1:])))
    if ctx.get("robust") is not None:
        p.append("<h2>7. Why cleaning matters (messy-data experiment)</h2><p class='note'>Same model, same clean test set. Raw data was corrupted on purpose "
                 "(units, rating text, duplicates, fat-finger and stale prices, matured bonds). 'Minimal hygiene' parses names and numbers but skips validity rules, de-duplication and outlier trimming.</p>"
                 + table(ctx["robust"], num_cols=tuple(ctx["robust"].columns[1:])))
    if ctx.get("drift") is not None:
        p.append("<h2>8. When the market changes: drift alarm</h2><p class='note'>Stress regime = spreads +60 bp and noise x1.7. "
                 "The monitor tests recent bonds with known prices; recalibrating uses 500 fresh bonds and retrains nothing. "
                 "Intervals become wider, which is the honest answer in a stressed market.</p>"
                 + table(ctx["drift"], num_cols=("coverage", "mean_width", "bonds_checked")))

    s = ctx["sample"]
    rows = pd.DataFrame({
        "Bond": [f"{_t(r.rating)} &middot; {_t(r.sector) if isinstance(r.sector, str) else 'n/a'} &middot; {r.tenor:.1f}y &middot; {r.coupon*100:.2f}%" for r in s.itertuples()],
        "Estimate": [f"{v:.2f}" for v in s["price"]],
        "90% interval": [f"{a:.2f} &ndash; {b:.2f}" for a, b in zip(s["price_lo"], s["price_hi"])],
        "Observed": [f"{v:.2f}" for v in s["obs_price"]],
        "In range?": ["<span class='ok'>yes</span>" if a <= o <= b else "<span class='bad'>no</span>"
                      for a, o, b in zip(s["price_lo"], s["obs_price"], s["price_hi"])],
        "Visual": [mini_interval(a, e, b, o) for a, e, b, o in zip(s["price_lo"], s["price"], s["price_hi"], s["obs_price"])],
        "Flag": [f"<span class='badge'>{_t(r.replace('+', ' + ').replace('_', ' '))}</span>" if r else "" for r in s["flag_reason"]],
    })
    p.append("<h2>9. Sample valuations</h2><p class='note'>Bar = interval, tick = estimate, dot = observed price (green inside, red outside). Full list in valuations.csv.</p>"
             + table(rows, num_cols=("Estimate", "Observed")))
    if "drivers" in s:
        ex = pd.DataFrame({"Bond": rows["Bond"].head(6), "Biggest price drivers (spread vs average bond)": [_t(x) for x in s["drivers"].head(6)],
                           "Closest traded comparables": [_t(x).replace(" | ", "<br>") for x in s["comparables"].head(6)],
                           "Comparables' median spread (bps)": [f"{v:.0f}" for v in s["comparable_spread_bps"].head(6)],
                           "Model spread (bps)": [f"{v:.0f}" for v in s["spread_bps"].head(6)]})
        p.append("<h2>10. Why this price?</h2><p class='note'>Every estimate comes with its reasons and the real bonds it resembles, the way a human valuer would justify it. "
                 "The comparables' median is an independent sanity check that does not use the boosted model.</p>"
                 + table(ex, num_cols=("Comparables' median spread (bps)", "Model spread (bps)")))
    if ctx.get("bench") is not None:
        b = ctx["bench"]
        L = b["single_bond_latency_ms"]
        bt = pd.DataFrame([{"batch size": f"{x['batch']:,}", "seconds": x["seconds"], "bonds per second": f"{x['bonds_per_s']:,}"} for x in b["batch_valuation"]])
        p.append(f"<h2>11. Speed</h2><p class='note'>{_t(b['env'])}. Single-bond valuation latency: p50 {L['p50']} ms, p95 {L['p95']} ms, p99 {L['p99']} ms. "
                 f"Bond maths alone: {b['pricing']['price_from_spread_bonds_per_s']:,.0f} bonds/s.</p>" + table(bt, num_cols=("seconds", "bonds per second")))
    p.append("</main></body></html>")
    return "".join(p)
