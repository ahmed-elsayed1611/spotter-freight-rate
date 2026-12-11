# Freight Rate Prediction — Spotter ML Assessment Report

*Repository: https://github.com/ahmed-elsayed1611/spotter-freight-rate. Code was written with help from an AI assistant; the analysis and modelling decisions are my own.*

## Summary

- **Result:** blend of tuned LightGBM and Ridge on log(price) → **1.72% MAPE / $42 MAE** on clean October loads (out-of-time), vs 3.79% / $82 for a $/mile baseline. Stable across Aug / Sep / Oct (1.9% / 2.3% / 1.7%); expected Nov–Dec ≈ 1.8% including unseen cities.
- **Biggest gain:** finding and removing 677 implausible prices (≈3× / ≈0.3× comparable loads) halved the error (6.3% → 2.5%).
- **Every decision tested:** A/B tests, rolling-origin months, an unseen-city test and a bias test; four plausible ideas were rejected because they made results worse.

## 1. Problem

Predict `posted_rate` (USD) for each truck load from its route, distance, equipment, weight, date and two market signals. Development data: 48,000 labelled loads (Jan–Oct 2025). Final predictions: 12,000 loads (Nov–Dec 2025) plus a fixed Lexington → Fort Wayne load for each day of December.

## 2. Key findings from exploration

1. **Skewed target.** `posted_rate` is right-skewed (skew 1.90); its log is close to symmetric (−0.49) → the model predicts log(rate).
2. **Distance dominates, with a taper.** Spearman correlation between distance and rate is 0.98, but the rate per mile falls from $2.95 (< 100 mi) to $1.91 (> 2,000 mi): short hauls carry fixed costs.
3. **Equipment premium is a constant multiplier.** Reefer +12.5% and Flatbed +8% over Dry Van in every distance band → suits a log-target model.
4. **Seasonality.** Median $/mile rises from $2.10 in January to a June peak of $2.33, dips in August and recovers in autumn; shared by all equipment types → date features are needed and a random split would leak.
5. **Weight and market.** After controlling for distance and equipment, weight (Spearman 0.43) and market_index (0.39) carry most of the remaining signal; quote_signal adds almost nothing (0.06) and shows no sign of target leakage.
6. **market_index is a national daily market level.** The date explains 97.8% of its variance; pickup, delivery, equipment, distance and weight explain ≤ 0.1%. It has a weekly cycle on top of the seasonal curve (monthly mean 0.93 in Jan → 1.30 in May → 0.89 in Sep → 0.96 in Oct; Nov–Dec 0.93).
7. **Lanes and cities.** 4,014 lanes (median 10 loads); 12.2% of Nov–Dec loads are on lanes never seen in training, and 8 cities appear only in Nov–Dec (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) → the model must generalise through distance and coordinates, not lane identity.
8. **Small effects.** City effects ≈ ±3% (the South is more expensive to leave, the Northeast cheaper); A→B vs B→A differ by 1.6%; weekday ≈ 2%; month end ≈ +0.7%.
9. **Drift.** Nov–Dec inputs match training on distance, weight and equipment, but market_index is lower (0.93 vs 1.08 overall; October 0.96) → October is the most representative test month.
10. **Noise floor.** Same lane, equipment and month: typical spread ≈ 3%; some groups reach 96% → strong sign of bad rows (§3).

## 3. Data-quality issues and how they were handled

| Issue | Count | Investigation | Decision |
|---|---|---|---|
| Negative `weight` | 292 (0.6%) | abs(negative) has the same distribution as positive weights (KS p = 0.70; same 5,000–47,500 range) and the same weight–price relationship. p = 0.70 means no difference was found, not proof of sameness; the second, independent check confirms it. | Sign error: abs() + `weight_was_negative` flag. |
| Missing `weight` | 300 (0.6%) | Priced like the rest (Mann-Whitney p = 0.66; equipment χ² p = 0.77) → missing completely at random (Little & Rubin). Weight cannot be predicted from any column (Spearman ≈ 0.00), so no imputation can beat the median. A/B: median + flag vs left empty for LightGBM → tie (2.47% vs 2.43%). | Left empty + `weight_missing` flag. |
| Missing `market_index` | 374 (0.8%) | Slightly cheaper loads (p = 0.03). Hid 2,000 known values and tested fills: global median MAE 0.143, month median 0.069, **same-day median 0.021** (within-day noise 0.025). | Same-day median + `mi_missing` flag; daily-level feature `mi_day`. |
| Implausible prices | 677 (1.4%) | Robust z-score (median/MAD, Iglewicz & Hoaglin) of log $/mile inside lane + equipment. Price vs normal for its group: 98.59% within 0.8–1.25×, 0.70% below 0.5×, 0.71% above 2×, **0.00% in between**. Real market moves are smooth, so ≈3× / ≈0.3× jumps are entry errors. | Removed from training. A/B: 6.28% → 2.47% clean October MAPE. Test targets are never cleaned. |
| Road / straight-line ratio up to 9.6× | 22 rows > 2× | All short city pairs; prices match the stated distance (6% error) not the straight line (91%) → coordinates are approximate. | Keep. |
| Duplicates | 0 | load_id and full rows checked | None needed. |

## 4. Validation and data split

Time-based split: train on Jan–Sep (43,147 loads), test on October (4,853; 4,773 "clean" after excluding implausible targets). A random split would let the model see the same days and market level it is tested on, so it would be optimistic (Hyndman & Athanasopoulos, rolling-origin evaluation). Robustness: rolling-origin folds (train on all earlier months, test on Jul, Aug, Sep, Oct) × 3 seeds, plus an unseen-city test.

## 5. Models

| Model (clean October rows) | MAE ($) | MAPE |
|---|---|---|
| Baseline: median $/mile by distance band + equipment × distance | 82.2 | 3.79% |
| Ridge on log(rate) | 56.1 | 2.39% |
| LightGBM on log(rate), untuned | 64.1 | 2.45% |
| Ridge + lane/city levels | 48.9 | 2.04% |
| LightGBM tuned + lane/city levels | 45.3 | 1.87% |
| **Final: 50/50 blend in log space, LightGBM averaged over 5 seeds** | **41.9** | **1.72%** |

MAPE on all October rows (including unpredictable entry errors): baseline 6.76%, final 4.73%.

- **Lane/city price levels:** for each lane, pickup city and delivery city, the average log price relative to comparable loads, shrunk towards 0 when few loads exist (k = 20, Micci-Barreca target encoding). Training rows get out-of-fold values (5 folds) so no row sees its own price (unit-tested); unseen lanes/cities get 0.
- **Tuning:** 24 LightGBM settings trained on Jan–Aug with early stopping on September; best: 63 leaves, min child 20, L2 = 5, Huber loss (robust to remaining noise).
- **Blend:** LightGBM and Ridge make partly different errors; 50/50 is used rather than the October-best weight, to avoid tuning on the test month.
- **A/B, weight median vs empty:** 4 months × 3 seeds, C better in 6 of 12 runs; paired bootstrap on October: +0.002 points, 95% CI [−0.008, +0.013] → no difference; simpler option kept.

## 6. Error analysis

| Segment (blend, clean October) | n | MAPE | Median bias |
|---|---|---|---|
| < 100 mi | 38 | 4.16% | +3.00% |
| 100–250 mi | 246 | 2.10% | −0.98% |
| 250–500 mi | 774 | 1.38% | −0.20% |
| 500–1,000 mi | 1,497 | 1.53% | +0.46% |
| 1,000–1,500 mi | 877 | 1.73% | +0.67% |
| 1,500–2,000 mi | 586 | 1.93% | +1.31% |
| > 2,000 mi | 755 | 2.12% | +1.66% |
| Dry Van / Flatbed / Reefer | 2,701 / 904 / 1,168 | 1.74% / 1.94% / 1.57% | |
| Lane with 1–4 / 10+ training loads | 352 / 3,224 | 1.89% / 1.68% | |

- **Short hauls are hardest** (few examples, high fixed cost per mile).
- **Unseen cities:** hiding 8 random cities from training (3 repeats) gives ≈2.3% on loads touching them vs ≈1.7% otherwise → expected Nov–Dec clean MAPE ≈ 1.8%.
- **Is the +0.6% October bias systematic?** No — the same pipeline tested on Aug / Sep / Oct has bias +0.4% / −1.9% / +0.6%. Four fixes were tested and **rejected** because they made every month worse: recency weighting (1.74% → up to 3.33%), removing day-of-year (→ 3.06%), a market-relative target (→ 3.44%), and level calibration from the previous month (→ 2.77%).

## 7. December prediction

Final model retrained on all clean Jan–Oct loads. 12,000 Nov–Dec predictions (none missing, $210–$6,717); score.py validated both output files.

**Fixed December load** (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb): the input file has no market_index or quote_signal, so each day uses the median of that day's Nov–Dec loads (market_index is a national daily level, §2.6). Predicted price: **$830–$849**, with a weekly cycle that tracks the daily market level (correlation 0.96). For comparison, similar Dry Van loads (300–420 mi) had a median of $842 in October.

![December chart](../outputs/scorer_results/candidate_december.png)

## 8. Limitations and next steps

- **Entry errors in evaluation data:** if Nov–Dec contains the same ≈3× / ≈0.3× prices, the measured error on all rows will be ≈5% regardless of model.
- **Holidays:** Thanksgiving and Christmas are not in the training period; their effect cannot be learned.
- **Dates beyond training:** the seasonal signal for Nov–Dec is extrapolated from late October.
- **Next steps:** holiday features once a full year is available; a trailing 7-day market feature to reduce reliance on day-of-year; quantile models for price ranges; monitoring error by segment and monthly retraining.

## 9. How to run

```
pip install -r requirements.txt -r requirements-dev.txt     # after copying the 4 CSVs into data/
python scripts/validate.py     # October validation report
python scripts/predict.py      # outputs/validation_predictions.csv + December file
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results
pytest -q                      # 3 tests: output format, December sanity, no leakage
```
