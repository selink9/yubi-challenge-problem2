# Yubi Challenge - Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Prices thinly traded bonds and returns a point estimate **plus a confidence interval whose
stated coverage is statistically validated** (conformal prediction).

## Run (one command, ~10 s)
```
make run        # builds a deliberately messy raw export, cleans it, trains, evaluates, writes reports/
make test       # full invariant / edge-case suite (71 tests)
make bench      # latency / throughput table
make docker     # same thing inside the pinned container
```
Outputs: `reports/report.html` (open in a browser) and `reports/valuations.csv`.

## Use it on your own data
```
python -m yubi_val.cli clean  --input raw.csv --out data/clean.csv          # audit + rejected rows
python -m yubi_val.cli value  --labeled traded.csv --query unpriced.csv      # price + interval + flag
```
Column names are matched flexibly (e.g. "Credit Rating", "Coupon (%)", "Residual Maturity").
Required: rating, tenor (or maturity_date + trade_date), coupon; plus price for training data.

## Flow
1. **Ingest** raw CSV (any column naming, units, rating text such as `CRISIL AA+ (CE)/Stable`).
2. **Clean & validate** (`preprocess.py`): normalise names/ratings/sectors/units, derive tenor from dates,
   fill a missing G-Sec yield from the benchmark curve, reject impossible rows *with a reason*
   (matured bonds, impossible prices, negative implied spread, duplicates). Everything is counted.
3. **Profile** (`analysis.py`): missingness, spread by rating, rank correlations.
4. **Split** into train / calibration / test (disjoint). Gross label outliers are trimmed from
   **train only**, so the calibration set stays honest.
5. **Point model** (`models.py`): LightGBM predicts the credit *spread* (monotone in rating);
   price comes from exact bond maths (`bond.py`).
6. **Difficulty model** (`conformal.py`): a second model predicts the size of the error,
   trained on out-of-fold residuals.
7. **Conformal calibration**: scale held-out errors by difficulty, take the finite-sample
   corrected quantile -> interval that widens for illiquid bonds.
8. **Output**: price, [low, high], a `low_confidence` flag with a reason
   (`missing_features`, `tenor_out_of_range`, `wide_interval`), the top price drivers and the nearest traded comparables.
9. **Monitor**: test recent bonds with known prices; if coverage drops, recalibrate (no retraining).
10. **Report** (`report.py`): HTML with calibration curve, coverage by liquidity, cleaning audit, rival comparison, drift demo, speed.

## Extras beyond the brief
* **Per-liquidity-group calibration** (Mondrian conformal): each liquidity quartile gets its own width,
  so coverage holds inside every group, not only on average.
* **Rival comparison** (`cli compare`): plain quantile regression claims 90% but delivers about 83%.
* **Why-this-price** (`explain.py`): per-bond drivers (exact tree contributions) and the nearest traded comparables.
* **Drift alarm + cheap recalibration** (`monitor.py`, `cli drift-demo`): binomial + KS tests on recent bonds.
* **Benchmarks** (`make bench` -> reports/benchmark.md): latency, throughput, fit-time scaling.
* **Messy-data experiment** (`cli robustness`): proves the cleaning layer, with an unmodified clean-data ceiling.

## Layout
`src/yubi_val/` bond.py, data.py, preprocess.py, analysis.py, models.py, conformal.py,
evaluation.py, baselines.py, explain.py, monitor.py, bench.py, messy.py, report.py, cli.py - `tests/` unit, edge-case and invariant tests.

## Data note
Training data is a documented synthetic generator with a known ground truth (see `data.py`),
because no public dataset is bundled. Numbers on real bonds will differ.
