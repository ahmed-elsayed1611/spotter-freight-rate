# Freight Rate Prediction — Spotter ML Assessment

**Video walkthrough (Loom):** https://www.loom.com/share/7a996a05817a4f069fb05b52f9d06eb8

Predict `posted_rate` (USD) for truckload freight from route, distance, equipment, weight, date and two market signals.

| Model (out-of-time test: train Jan–Sep, test October) | MAPE clean | MAE clean | MAPE all rows |
|---|---|---|---|
| Baseline: median $/mile by distance band × equipment | 3.79% | $82 | 6.76% |
| Ridge on log(rate) + lane/city levels | 2.04% | $49 | 5.07% |
| LightGBM (Huber, tuned) + lane/city levels, 5 seeds | 1.84% | $45 | 4.83% |
| **Final: 50/50 blend in log space** | **1.72%** | **$42** | **4.73%** |

*Clean* excludes the ≈1.7% of October loads whose own price is an entry error (≈3× or ≈0.3× comparable loads); no model can predict those.
Robustness: same pipeline tested on August / September / October = 1.9% / 2.3% / 1.7%; loads touching cities hidden from training ≈ 2.3% → expected Nov–Dec ≈ 1.8%.

## Quick start

```bash
# 1) copy the 4 Spotter CSVs into data/
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
python scripts/validate.py      # October validation  -> outputs/validation_report.csv
python scripts/predict.py       # final files         -> outputs/validation_predictions.csv, december_chart_inputs_completed.csv
python score.py --predictions outputs/validation_predictions.csv \
                --december-predictions outputs/december_chart_inputs_completed.csv \
                --output-dir outputs/scorer_results
pytest -q                       # output format + no-leakage tests
```
Runtime: a few minutes on a laptop CPU. Python 3.10+. Submitted file: `outputs/validation_predictions.csv`.

## Repository layout

```
data/                 put the 4 Spotter CSVs here (not committed, see data/README.md)
src/freight/
  config.py           every constant and hyper-parameter in one place
  data.py             loading + basic columns
  cleaning.py         data-quality rules (each backed by a test in notebook 02)
  features.py         model inputs; smoothed out-of-fold lane / city price levels
  models.py           baseline, Ridge, LightGBM, blend
  evaluate.py         MAPE / MAE / bias
scripts/              validate.py (October test), predict.py (final outputs)
notebooks/            01_eda → 02_data_quality → 03_modelling → 04_tuning → 05_final (the reasoning, with outputs)
outputs/              submitted predictions, validation report, December chart
reports/              report.pdf (submitted) + report.md (source)
tests/                output-format and leakage tests
score.py              Spotter's scorer, unchanged
```

## Key decisions (details and evidence in the report)

1. **Target:** log(price). Price is right-skewed (skew 1.90 → −0.49) and effects are multiplicative (Reefer +12.5% at every distance).
2. **Split:** by time, never random. Train Jan–Sep, test October (closest market level to Nov–Dec); rolling-origin check on Aug/Sep/Oct.
3. **Data quality:**
   - Negative weights (292) are sign errors: abs() matches the normal distribution (KS p = 0.70) *and* the same weight–price relationship → abs() + flag.
   - Missing weight (300) is random and unpredictable from any column → left empty for LightGBM + flag (A/B tie with median fill).
   - Missing market_index (374) → same-day median (7× more accurate than a global median: market_index is a national daily level) + flag.
   - Implausible prices (677, ≈3× or ≈0.3× comparable loads, nothing between 1.25× and 2×) → removed from training; A/B: error 6.3% → 2.5%.
4. **Features:** distance, equipment, weight, market signals, coordinates, day of year / week, and smoothed lane / pickup-city / delivery-city price levels computed out-of-fold (no row sees its own price; unseen lanes and cities fall back to average).
5. **Model:** LightGBM (Huber loss, tuned on September with early stopping) blended 50/50 with Ridge; errors partly cancel.
6. **Tested and rejected:** recency weighting (worse), removing day-of-year (worse), market-relative target (worse), last-month level calibration (worse; monthly bias changes sign: +0.4% / −1.9% / +0.6%).

## December chart

Fixed load Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb. The input file has no market signals, so each day uses the median `market_index` and `quote_signal` of that day's Nov–Dec loads. Predictions: $830–$849, with a weekly cycle that tracks the daily market level (correlation 0.96).

![December chart](outputs/scorer_results/candidate_december.png)

## Limitations

- Thanksgiving / Christmas are not in the training period; holiday effects cannot be learned.
- Nov–Dec dates are beyond the training range; the seasonal signal is extrapolated from late October.
- 12% of Nov–Dec loads touch one of 8 cities never seen in training (handled through coordinates, ≈+0.6 points error).
- If Nov–Dec contains the same entry errors as training, the measured error on all rows will be ≈5% regardless of model.

## Note on tools

Code was written with help from an AI assistant; the analysis and modelling decisions are my own.
