# Dubai food delivery time: prediction model report

## Summary

- The model predicts delivery time with a **typical error of about 6.6 minutes** (RMSE 6.66 on unseen test orders, MAE 4.8). It explains about **67% of the variation** in delivery time.
- That is **44% better than guessing the average** (RMSE 11.8) and 3.4% better than a plain linear regression (RMSE 6.86).
- Scores on cross-validation (6.62) and on the held-out test set (6.66) agree closely, and there is no sign of overfitting or data leakage.
- **The model is close to the limit of what this data can explain.** Orders with near-identical details still differ by about 6.2 minutes, so most of the remaining error is variation the columns don't capture. Better accuracy needs new information, such as restaurant preparation time and courier availability, rather than more modelling.
- **Main drivers:** distance, food type (seafood, grills and pizza are slowest), vehicle (cars are slowest), traffic, number of items, and time of day (evening and lunch peaks).

## 1. Data quality issues found

The raw file has 10,000 rows and 10 columns. Every issue below was listed before anything was changed.

| Issue | Rows | What was done |
|---|---|---|
| Exact duplicate rows (all 130 repeated `order_id`s are full copies) | 130 | Removed |
| Inconsistent labels: `dubai marina`, `JVC`, `Downtown` (area); `Burger` (food); `Med`, `high` (traffic) | ~890 | Merged into canonical labels |
| `Motorcycle` → Motorbike; `Bike` → **Bicycle** | 305 | Merged. No "Bike" trip exceeds 6 km, the same as Bicycle (24% of Motorbike trips do) |
| Distance entered in **metres** (600–17,500; all multiples of 100; ÷1000 gives 0.6–17.5 km) | 54 | Converted to km |
| `items_in_order` = 0 (an order cannot have zero items) | 30 | Treated as missing, then imputed |
| Missing values: distance 231, items 239, traffic 278, weather 295 | — | Imputed inside the pipeline (fitted on training data only) |
| Negative delivery time (−61 to −21, apparently sign-flipped) | 25 | **Removed** (target errors are never rewritten) |
| Delivery time recorded in **seconds** (1,320–3,840; all multiples of 60) | 35 | **Removed**. Converting them would mean rewriting the target, so they were dropped |

**In total, 190 rows were removed (1.9%) and 9,810 kept.** No slow deliveries were removed. The longest valid delivery is 125 minutes, and the smallest erroneous value is 1,320. `order_id` is excluded from the features; it has no relationship with delivery time (Spearman correlation 0.007).

All cleaning that keeps rows (label fixes, unit conversion, zero items) lives inside the saved pipeline. New orders are therefore cleaned exactly like the training data, and inputs like "jvc", "med" or "motorcycle" work.

## 2. Method

1. **Split:** 20% test set (1,962 orders, `random_state=42`), held out before any imputation, encoding or tuning.
2. **Validation:** repeated 5-fold cross-validation (3 repeats, 15 folds) on the training set. All imputers, encoders and scalers are fitted inside each training fold.
3. **Imputation (traffic and weather):** three options were compared: an "Unknown" category, the most frequent value, and the most frequent value for that time of day.
   - The differences were tiny (≤ 0.03 min).
   - Missing-value flags helped slightly in every case.
   - The chosen setup was "Unknown" + flags for tree models and most-frequent-by-time-of-day + flags for linear models.
4. **Feature selection:** greedy forward selection. A feature was kept only if its cross-validated gain exceeded one standard error (paired across the same folds).
   - Linear models kept **distance × traffic** (−0.11 min) and **distance × vehicle** (−0.02 min).
   - Tree models kept **none** of the eight candidates. They already learn these interactions themselves.
5. **Models:** eight models plus a mean baseline, all on the same folds; the top three were then tuned with Optuna (see section 3).
   - **Tuning:** 100 trials each, run on a separate fold split to limit selection bias.
   - **Early stopping:** boosting models used an inner slice of each training fold, never the validation fold.
6. **Log-transformed target:** tested and rejected. It was worse for all three models.
7. **Ensembles:** a weighted blend (weights fitted with nested CV) and a stacked ensemble (Ridge meta-model). Both beat the best single model by slightly more than one standard error. The stack was best and became the final model.

## 3. Results

### Model comparison (cross-validated RMSE in minutes, lower is better)

| Model | Default | Tuned |
|---|---|---|
| Mean baseline | 11.78 | — |
| Linear regression (base features) | 6.86 | — |
| Linear regression (+ interactions) | 6.73 | — |
| Ridge | 6.73 | 6.73 |
| Random Forest | 7.26 | — |
| Extra Trees | 7.58 | — |
| HistGradientBoosting | 6.84 | — |
| XGBoost | 6.87 | — |
| LightGBM | 6.78 | 6.65 |
| CatBoost | 6.67 | **6.64** |
| Log-target CatBoost | — | 6.66 |
| Weighted blend (CatBoost 0.48, LightGBM 0.27, Ridge 0.25) | — | 6.63 |
| **Stacked ensemble (final)** | — | **6.62** |

### Final model: stacked CatBoost + LightGBM + Ridge

| | RMSE | MAE | R² |
|---|---|---|---|
| Train | 6.19 | 4.37 | 0.72 |
| Cross-validation (15 folds) | 6.62 ± 0.16 | 4.65 | 0.68 |
| **Test (scored once)** | **6.66** | **4.77** | **0.67** |

- **Overfitting:** none flagged. Train RMSE is 94% of CV RMSE, and the test score falls within the CV range.
- **Leakage checks:**
  - Duplicates were removed before the split.
  - `order_id` is not used as a feature.
  - Only 3 of 1,962 test rows exactly match a training row, which is expected by chance with these few categories.
  - The RMSE is not suspiciously low; it sits right at the estimated noise level.

### Where the model errs (test set)

- **By group:** errors are fairly even across areas (RMSE 5.7–7.3), traffic levels (6.3–7.0) and times of day (5.4–7.8).
  - Highest: **car** deliveries (7.9; longer and more variable trips) and **morning** orders (7.8; the fewest training examples).
  - Average bias is under ±1.2 minutes in every group, so no group is systematically over- or under-predicted.
- **Worst predictions:** the 10 worst errors are all **under-predictions** of unusually slow deliveries. The orders took 64–94 minutes, and the model predicted 30–61. Nothing in the recorded columns signals these delays, as the predicted-vs-actual plot shows. Full list: `outputs/test_worst10.csv`.

Plots: `outputs/pred_vs_actual.png`, `outputs/residuals.png`, `outputs/shap_importance.png`, `outputs/shap_beeswarm.png`, `outputs/learning_curve.png`.

## 4. What drives delivery time

SHAP importance comes from the CatBoost component, in minutes of average impact per order. Average times are from the training data.

1. **Distance** (5.4 min impact): the strongest driver; time rises steadily with km.
2. **Food type** (4.2): seafood (46.8 min avg), grills (45.4) and pizza (42.0) are much slower than desserts (32.5), sandwiches (33.4) and salads (33.6). This most likely reflects preparation time.
3. **Vehicle** (2.2): cars average 45.4 min against 37 for motorbikes and bicycles. Cars also do longer trips, and the effect remains after accounting for distance.
4. **Items in order** (1.8): bigger orders take longer.
5. **Traffic** (1.7): low 35.3 → medium 38.2 → high 41.5 min. High traffic hurts more on long trips (the distance × traffic effect).
6. **Time of day** (1.4): evening (41.0) and lunch (39.8) peaks; late night is fastest (34.2).
7. **Area** (1.2): Dubai Silicon Oasis and JVC are slowest (~40.8); Deira and Jumeirah are fastest (~36.6).
8. **Weather** (0.8): rain (+6.7 min vs clear) and sandstorms (+2.9) slow deliveries. Few orders had these conditions.

## 5. Why accuracy has plateaued, and what would help

- **Noise estimate:** 265 groups of near-identical orders (same area, food, time, traffic, weather, vehicle, items and distance within 0.5 km) still vary with a standard deviation of **6.2 minutes**. The model's error is 6.6 minutes. So **roughly 85–90% of the remaining squared error is noise** the columns cannot explain. A perfect model with these columns would still miss by about 6 minutes.
- **More of the same data barely helps:** the learning curve gains just 0.02 min going from 5,000 to 6,300 training rows. Doubling the data might gain about 0.1 minute.
- **Tuning has run out:** tuning, feature engineering and ensembling together gained about 0.24 minutes over a linear model with interactions. The last steps gained hundredths.

**Data that would most likely help:**
- **Restaurant preparation time** or the restaurant's current order backlog. Food type is the second-strongest driver, which suggests kitchen time matters.
- **Courier availability**, waiting time at pickup, and courier ID or experience.
- **Exact order timestamps** (day of week, holidays, Ramadan hours) instead of five broad time-of-day buckets.
- **Real route distance and live traffic speed** instead of a three-level traffic label.
- **Building access details** (tower drop-offs, gated communities) for the final-minutes delay.

## 6. Limitations

- **Long tail under-predicted:** very slow deliveries (over 60 minutes) are consistently under-predicted. Treat estimates as "typical time". A delivery can run 30+ minutes late for reasons outside this data.
- **Small groups are less reliable:** fog (57 rows), rain (271) and morning orders have few examples, so their estimates are less certain.
- **Cleaning assumptions:**
  - Distances over 100 km are assumed to be in metres. A genuinely long trip would be misread, but no Dubai delivery is that long.
  - Rows with invalid delivery times were dropped, not converted. If the seconds-to-minutes reading is right, ~35 valid orders were lost; that's 0.4% of the data.
- **Static data:** the data covers 8 areas and 8 food types. New areas, cuisines or vehicle types are accepted but receive no specific adjustment.
- **Process note on the test set:** during a 2-trial debugging run, before a safe debugging mode was added, the test set was scored once by mistake (RMSE 6.67). No modelling choice was changed afterwards. The final model selection is fully automated from cross-validation in `train.py`.

## 7. Files

| File | Purpose |
|---|---|
| `train.py` | Full reproducible pipeline: `pip install -r requirements-train.txt`, then `python train.py` (about 21 min on 16 cores); `--smoke` for a quick run that never touches the test set |
| `delivery_pipeline.py` | Cleaning and feature transformers used inside the saved model |
| `predict.py` | `python predict.py --area "Dubai Marina" --food_type Pizza --time_of_day Evening --distance_km 4.2 --items_in_order 3 --traffic_level High --weather Clear --vehicle_type Motorbike` |
| `model.joblib` | The complete fitted pipeline, including cleaning |
| `app.py` | Web app (Streamlit Community Cloud main file) |
| `api.py`, `render.yaml`, `requirements-api.txt` | Optional REST API (e.g. on Render) |
| `web/`, `netlify.toml` | Optional static form for Netlify that calls the API |
| `requirements.txt` | Pinned runtime libraries for the model and Streamlit app (Python ≥ 3.11) |
| `requirements-train.txt` | Adds Optuna, SHAP and matplotlib, needed to rerun `train.py` |
| `packages.txt` | System library (`libgomp1`) that LightGBM needs on Streamlit Cloud |
