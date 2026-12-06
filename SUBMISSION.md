# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Keshav Arora
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT), Vellore | 23BDS0296
**GitHub Repository Link:** https://github.com/selink9/yubi-challenge-problem2.git
**Target Commit Hash:** ddf3df6e403132ade5b189b5674e8399af62c48a 

## 1. Problem Definition
Thinly traded bonds have no reliable market price. The engine must output a point price plus an interval whose stated confidence is statistically valid (a "90%" interval must contain the true price about 90% of the time), and stay reliable on messy inputs and when the market shifts.

## 2. Solution Approach with use case
An analyst values unquoted bonds:
1. Supply a raw CSV of traded bonds (with prices) and a CSV of bonds to value (`make run`, or `cli value`).
2. The cleaning layer fixes units, rating text and duplicates, and rejects impossible rows with a reason code.
3. The engine returns price, 90% interval, a low-confidence flag with its reason, the top price drivers and the nearest traded comparables.
4. A monitor tests recent bonds with known prices and recalibrates if coverage drops.

Trade-offs: predict spread, not price (price is exact maths, so the model learns only credit/liquidity). Conformal over quantile regression: guaranteed validity over unchecked sharpness. Adaptive per-liquidity widths cost about 3% extra width for uniform coverage.

## 3. User Interface Design
CLI plus a self-contained HTML report (`reports/report.html`): cleaning audit, calibration curve, coverage by liquidity, interval visuals, explanations.

## 4. System Architecture & Technical Approach
Formulation: spread s = yield − G-Sec benchmark. Price P(y, coupon, tenor, frequency) is exact and strictly decreasing in y. A LightGBM model ŝ(x), monotone in rating, predicts spread. A second LightGBM σ̂(x) predicts error size from out-of-fold residuals (in-sample residuals are too small).

Normalised split conformal with Mondrian groups (four liquidity quartiles): score r = |s − ŝ| / σ̂ on a held-out calibration set; q_g is the ⌈(n_g+1)(1−α)⌉-th smallest score; interval ŝ ± q_g·σ̂, mapped to price by monotonicity.

Why: boosted trees suit mixed, partly missing tabular data; conformal gives distribution-free finite-sample coverage; per-group quantiles extend it to each liquidity group. Bond maths is vectorised NumPy; training is deterministic.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (tested): price_lo ≤ price ≤ price_hi and price_lo > 0; identical input gives identical output; price↔yield round-trip within 1e-9; calibration data is never trimmed (outliers are trimmed from train only); coverage stays near target across 12 datasets and in every liquidity bucket; cleaning is idempotent and every rejected row carries a reason.

Edge cases: missing features (flagged), curve shift of +150 bp on unseen data, too-small calibration set (rejected), matured bonds, fat-finger and stale prices, duplicates, unsupported ratings (BBB−, D, NR), percent-versus-decimal units, stress regime with alarm. 71 tests.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12.3, x86_64, one thread, pinned dependencies (LightGBM 4.7.0). Data: documented synthetic generator (Indian-style AAA–BBB bonds, heteroscedastic Student-t noise). No real data was used.

- Accuracy, 750 clean held-out bonds: spread MAE 18.6 bps (noise floor 17.4; baseline 27.4); price MAE 0.69 against 1.03.
- Coverage, 4 datasets pooled, target 90%: quantile regression 83.1% (least-liquid 78.2%); conformal adaptive + Mondrian 89.2% (least-liquid 90.0%); mean width 3.06 price points.
- Messy data, 6 seeds: full cleaning 18.5 bps against 202 with minimal hygiene.
- Drift: stress regime coverage 30.6%, alarm fires, recalibration on 500 bonds restores 90.3%.
- Speed: 4.2 ms per bond (p50, p99 6.8); about 41,000 bonds/s in batch; fit 3.8 s at 30,000 bonds; full run about 20 s.

Limitations: the low-confidence flag is only about 3× better than random; real data will perform worse than these synthetic results.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: validity over sharpness; synthetic data (no dataset provided); fixed-coupon bullet maths (no options or day-count calendars).

At 10× scale: LightGBM inference dominates (1M bonds ≈ 25 s), so use batch workers or compiled trees. The spread solver (49,000 bonds/s, training only) needs a vectorised Newton method. Comparables cost O(reference size) per query, so use a KD-tree or ANN index. Drift needs scheduled rolling-window recalibration.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for design and code; pytest to verify.

Flaws found:
1. Bond pricing crashed on scalar input; tests caught it, fixed with broadcasting.
2. The report scored a model trained on untrimmed data, so LightGBM barely beat the baseline (30.5 vs 31.3 bps). I joined cleaned rows to ground truth by ISIN: only 0.8% of labels were bad, but L2 boosting chased them. Fix: score the trimmed-trained model; regression test added.
3. The AI flagged an "87% coverage weak spot"; pooling 20 datasets showed it was the minimum of four noisy estimates, not a real gap.
4. The first low-confidence flag used spread-space width (precision 9%); price-space width raised it to 17.5%.
