**By Emily Liu and Alva Huang**  
DSC 80 — Final Project, UC San Diego

---

## Introduction

Our central question is: **do severe-weather outages tend to last longer than equipment-failure outages?**

We investigate the Purdue LASCI major U.S. power-outages dataset, which has **1,534 rows** (each representing one major state-level power-outage event, rather than every routine household interruption) and **56 columns**, covering the continental United States from January 2000 through July 2016. Our question and dataset matter because understanding how outage duration differs by cause directly affects households, hospitals, and electric utilities: a brief interruption and a multi-day blackout require very different emergency preparation, backup-power planning, and repair-crew mobilization.

The table below describes the columns relevant to our exploratory analysis, missingness investigation, hypothesis test, and predictive modeling:

| Column | Description and role in this project |
|:-------|:-------------------------------------|
| `OBS` | Unique source event identifier used to verify record integrity. |
| `CAUSE.CATEGORY` | Broad reported outage cause (e.g., `severe weather`, `equipment failure`); defines the comparison groups in EDA, missingness testing, and hypothesis testing. |
| `OUTAGE.DURATION` | Reported outage duration in minutes; primary outcome variable and regression target. |
| `OUTAGE.START.DATE`, `OUTAGE.START.TIME` | Reported start date and clock time, combined into a `pd.Timestamp` column `OUTAGE.START` for cleaning and onset-time feature engineering. |
| `OUTAGE.RESTORATION.DATE`, `OUTAGE.RESTORATION.TIME` | Reported restoration date and clock time, combined into a `pd.Timestamp` column `OUTAGE.RESTORATION` to audit reported durations. |
| `CUSTOMERS.AFFECTED` | Reported number of customers affected; analyzed for missingness mechanisms (NMAR/MAR/MCAR) and explored alongside duration. |
| `U.S._STATE`, `MONTH` | State and calendar month of outage onset; used as baseline and final model inputs. |
| `CLIMATE.REGION` | Static U.S. geographic climate region of the event's state; used as an onset-known regional feature in the final model. |
| `CLIMATE.CATEGORY` | Broad cold/normal/warm climate episode classification; used in the missingness dependency analysis. |

---

## Data Cleaning and Exploratory Data Analysis

### Data Cleaning

Our cleaning steps were guided by how the Purdue LASCI Excel workbook (`Masterdata` sheet) was generated and recorded:

- **Excel layout and identifier checks:** Rows 1–5 contain title and metadata notes, row 6 holds variable names, row 7 lists measurement units, and the first column (`variables`) is an empty formatting column. We loaded row 6 as the header, skipped row 7, dropped the empty column, standardized blank/whitespace-only cells to `NaN`, normalized `CAUSE.CATEGORY` text to stripped lowercase, and confirmed all 1,534 `OBS` IDs are non-null and unique.
- **Combining timestamps (`OUTAGE.START` and `OUTAGE.RESTORATION`):** Following the dataset specification, we combined `OUTAGE.START.DATE` with `OUTAGE.START.TIME` into a single `pd.Timestamp` column (`OUTAGE.START`), and did the same for `OUTAGE.RESTORATION`. Whenever a clock time was missing in the original log, we left the combined timestamp as `NaN` rather than inventing midnight (`00:00`), which would fabricate onset hours. Timestamps remain timezone-naive because the source records do not specify local timezones.
- **Preserving zeros, missing values, and reported durations:** We verified that all observed `OUTAGE.DURATION` and `CUSTOMERS.AFFECTED` values are nonnegative (0 invalid numeric values). We **retained the 78 reported zero-minute outages** because utility logs can record a `0` for brief or sub-minute reportable disturbances due to reporting resolution; recoding zeros as missing would bias the lower tail upward. Conversely, we **kept the 58 missing durations and 443 missing customer counts as `NaN`** rather than filling them with zero, excluding missing rows only when a specific plot, test, or model target requires that column. Finally, in **31 records**, the reported `OUTAGE.DURATION` differed from `OUTAGE.RESTORATION - OUTAGE.START` by more than one minute (with 0 negative elapsed intervals); because restoration timestamps can reflect rounding or log entry lags, we retained the officially reported `OUTAGE.DURATION` consistently rather than silently overwriting it.

Here are the first five rows of the cleaned DataFrame (key columns shown):

| OBS | U.S._STATE | CAUSE.CATEGORY | OUTAGE.START | OUTAGE.RESTORATION | OUTAGE.DURATION |
|----:|:-----------|:---------------|:-------------|:-------------------|----------------:|
| 1 | Minnesota | severe weather | 2011-07-01 17:00:00 | 2011-07-03 20:00:00 | 3060.0 |
| 2 | Minnesota | intentional attack | 2014-05-11 18:38:00 | 2014-05-11 18:39:00 | 1.0 |
| 3 | Minnesota | severe weather | 2010-10-26 20:00:00 | 2010-10-28 22:00:00 | 3000.0 |
| 4 | Minnesota | severe weather | 2012-06-19 04:30:00 | 2012-06-20 23:00:00 | 2550.0 |
| 5 | Minnesota | severe weather | 2015-07-18 02:00:00 | 2015-07-19 07:00:00 | 1740.0 |

### Univariate Analysis

Across the 1,476 events with observed durations, the median duration is about **11.7 hours**, while the mean is **43.8 hours**, indicating strong right-skew driven by rare multi-day and multi-week blackouts. Plotting `log(1 + duration in minutes)` compresses the extreme right tail so the overall spread is readable while still keeping the 78 reported zero-minute outages visible at `0`.

<iframe src="assets/duration_distribution.html" width="800" height="550" frameborder="0"></iframe>

### Bivariate Analysis

Severe-weather outages have a median duration of **41.0 hours** (middle 50%: 14.5–82.0 hours across 744 observed events), compared with **3.7 hours** (middle 50%: 1.9–11.7 hours across 55 observed events) for equipment failures. Although the interquartile ranges do not overlap—suggesting substantially longer typical durations during severe weather—both categories contain extreme outliers and overlapping overall ranges, motivating a formal statistical test.

<iframe src="assets/duration_comparison.html" width="800" height="550" frameborder="0"></iframe>

### Interesting Aggregates

We grouped all 1,534 records by `CAUSE.CATEGORY` to compare event frequency, missing-duration counts, median duration, and mean duration side by side:

| Cause | Total records | Observed durations | Missing durations | Median hours | Mean hours |
|:------|--------------:|-------------------:|------------------:|-------------:|-----------:|
| fuel supply emergency | 51 | 38 | 13 | 66.00 | 224.73 |
| severe weather | 763 | 744 | 19 | 41.00 | 64.73 |
| public appeal | 69 | 69 | 0 | 7.58 | 24.47 |
| equipment failure | 60 | 55 | 5 | 3.68 | 30.28 |
| system operability disruption | 127 | 123 | 4 | 3.58 | 12.15 |
| islanding | 46 | 44 | 2 | 1.29 | 3.34 |
| intentional attack | 418 | 403 | 15 | 0.93 | 7.17 |

**Why this table is significant:**
- **Context for our central question:** Although fuel-supply emergencies have the longest median duration (66.00 hours), they are relatively rare (51 events). **Severe weather** is the dominant practical driver of prolonged U.S. blackouts because it combines the highest event frequency (**763 of 1,534 records**, ~49.7%) with the second-longest median duration (**41.00 hours**)—more than **11×** the median duration of equipment failure (**3.68 hours**). By contrast, intentional attacks occur frequently (418 records) yet are typically resolved within an hour (0.93 hours median).
- **Direct impact on testing and modeling:** Across every cause, `Mean hours` is dramatically higher than `Median hours` (e.g., 64.73 vs. 41.00 hours for severe weather; 30.28 vs. 3.68 hours for equipment failure), showing how extreme multi-week outliers pull arithmetic means upward—directly justifying our `log(1 + duration)` transformation in Step 4 and **MAE** as our primary regression metric in Steps 5–7. The sharp sample-size imbalance (`744` vs. `55` observed durations) and unequal missingness across causes (e.g., 13 of 51 fuel-supply emergencies missing duration) also motivate using a non-parametric permutation test and carefully auditing missingness.

We also built a pivot table of median outage duration (hours) across `CAUSE.CATEGORY` × `CLIMATE.CATEGORY` (`cold`, `normal`, `warm`) in our notebook to check whether the duration gap depends on climate episode:

| Cause | Cold (median h) | Normal (median h) | Warm (median h) |
|:------|----------------:|------------------:|----------------:|
| fuel supply emergency | 132.75 | 48.00 | 311.95 |
| severe weather | 38.66 | 41.85 | 42.00 |
| public appeal | 18.21 | 8.25 | 5.00 |
| equipment failure | 3.03 | 3.58 | 7.46 |
| system operability disruption | 3.57 | 3.73 | 3.29 |
| islanding | 3.22 | 0.53 | 1.31 |
| intentional attack | 1.53 | 0.25 | 1.22 |

**Significance of the pivot table:** Severe-weather outages stay consistently long (**38.66–42.00 hours** median) across `cold`, `normal`, and `warm` climate categories, remaining roughly **5× to 12× longer** than equipment-failure outages (**3.03–7.46 hours**) in every climate regime. This shows the severe-weather vs. equipment-failure duration gap is not driven solely by one climate category.

---

## Assessment of Missingness

`CUSTOMERS.AFFECTED` is missing for 443 of 1,534 events (28.9%). This could be **NMAR**: low-impact events may be recorded without a precise count, and very large, dispersed events may be difficult to count. The true, unobserved number could therefore affect reporting even after accounting for observed characteristics. This is a plausible mechanism, not a conclusion established by the data. Utility incident logs, reporting thresholds, and whether an estimate was requested could help explain the missingness and make a MAR assumption more defensible.

We compared the category distributions of `CAUSE.CATEGORY` and `CLIMATE.CATEGORY` between rows with missing and observed customer counts. For each test, the null is independence between customer-count missingness and that column; the alternative is a difference in category distributions. We used total variation distance (TVD), 10,000 shuffles of the missingness indicator, and corrected right-tail Monte Carlo p-values. Larger TVD favors the alternative. A Bonferroni threshold of 0.025 controls the family significance level at 0.05 for these two tests.

| Compared column | Records | TVD | p-value | Decision at 0.025 |
|:----------------|--------:|---------:|---------:|:----------------------------|
| Reported cause | 1,534 | 0.557434 | 0.000100 | Reject independence |
| Climate category | 1,525 | 0.035306 | 0.357164 | Fail to reject independence |

Customer-count missingness is strongly associated with cause. For example, counts are missing in 46 of 763 severe-weather records (6.0%) and 44 of 51 fuel-supply emergencies (86.3%). This makes MCAR implausible overall. The climate-category test excludes nine records with unknown climate category and finds no significant evidence of dependence on that particular variable. Failure to reject is not proof of independence, and neither test proves MAR or rules out NMAR. Shared events and reporting practices can also limit row-exchangeability assumptions.

<iframe src="assets/missingness_by_cause.html" width="800" height="550" frameborder="0"></iframe>

The rates above show why a complete-case analysis of customer impact may overrepresent some causes. No unknown customer count is replaced with zero.

<iframe src="assets/missingness_climate_null.html" width="800" height="550" frameborder="0"></iframe>

The observed climate-category TVD lies within the range commonly produced by shuffled missingness labels, consistent with the failure-to-reject decision.

---

## Hypothesis Testing

- **Null hypothesis:** The distribution of reported duration is identical for severe-weather and equipment-failure outages, so cause labels are exchangeable and the expected difference in mean `log(1 + duration in minutes)` is 0.
- **Alternative hypothesis:** Severe-weather outages have a larger mean `log(1 + duration in minutes)` than equipment-failure outages.
- **Test statistic:** Severe-weather mean `log(1 + duration)` minus equipment-failure mean `log(1 + duration)`.
- **Significance level:** α = 0.05 (one-sided permutation test with 10,000 shuffles; missing durations excluded, zeros retained).

**Why these choices fit our question:** Because our research question is directional—asking whether severe-weather outages tend to last *longer*—a one-sided signed difference in group means directly tests both magnitude and direction. Applying `log(1 + duration)` reduces the distortion from rare multi-week extreme values while retaining valid zero-minute outages. A permutation test is well-suited to these heavily right-skewed, unequal-sized groups (744 vs. 55) because it evaluates significance without assuming normality, and α = 0.05 provides a standard threshold for guarding against false positives.

The observed statistic was **2.082619**. None of the 10,000 shuffled statistics was as large, giving a corrected p-value of **1/10,001 ≈ 0.000100 < 0.05**. We reject the null under the test's assumptions. This supports an association with higher mean log-transformed duration for severe-weather outages in these records, though it does not prove causation—confounders such as location, year, shared storm events, or reporting practices could also contribute.

<iframe src="assets/hypothesis_permutation.html" width="800" height="550" frameborder="0"></iframe>

---

## Framing a Prediction Problem

We frame a **regression** problem to predict **`OUTAGE.DURATION`** (in minutes) at the moment a major outage is first reported. We chose `OUTAGE.DURATION` as our response variable because it directly extends our central question about outage length and addresses a practical operational need: an early estimate of whether an outage will last hours or multiple days helps utilities stage repair crews and helps households and critical facilities plan backup power.

**Time-of-prediction justification:** To prevent data leakage, we train only on attributes available at outage onset: location (`U.S._STATE`), onset calendar month (`MONTH`), static geographic climate region (`CLIMATE.REGION`), and the onset timestamp (`OUTAGE.START`). We explicitly exclude `OUTAGE.RESTORATION` and duration-derived columns (known only after power returns), confirmed `CAUSE.CATEGORY` (often finalized only after post-incident utility investigation), `CUSTOMERS.AFFECTED` and demand loss (final impact totals aggregated after the outage), and annual economic/consumption summaries (whose historical availability at the exact onset time is unverified).

**Evaluation metric:** We evaluate models primarily with **Mean Absolute Error (MAE, in minutes)** because it expresses typical error directly in interpretable minutes and is far less dominated by a few multi-week outliers than **RMSE** or **R²**, both of which square large residuals. We also report **RMSE** to monitor performance on extreme tail durations and use RMSE for our Step 8 seasonal fairness analysis.

---

## Baseline Model

Our baseline is a `DecisionTreeRegressor` (`criterion='absolute_error'`, `max_depth=3`, `min_samples_leaf=20`, `random_state=80`) using two original dataset columns: `U.S._STATE` and `MONTH`. Before encoding, the model uses **2 nominal categorical features, 0 ordinal features, and 0 quantitative (numerical) features** (so no numerical features are left as-is; treating month as nominal avoids imposing an artificial linear gap between December and January). All feature transformations and model training live inside a single `sklearn` `Pipeline` (`ColumnTransformer` → `DecisionTreeRegressor`): inputs are cast to nominal string labels, missing values are imputed with the training mode (`SimpleImputer(strategy='most_frequent')`), and both columns are transformed with `OneHotEncoder(handle_unknown='ignore')` (producing 61 encoded binary columns) before fitting the tree—ensuring preprocessing is fitted strictly on training data with no leakage.

To evaluate generalization to unseen future outages without temporal leakage, we trained on **1,219 events** from 2000–2013 (training MAE: **2,330.49 minutes**) and evaluated on a chronological unseen holdout of **257 events** from 2014–July 2016 (excluding the 58 rows with missing targets). We also compared the tree against a `DummyRegressor` that always predicts the training median (900 minutes).

| Model | Holdout MAE (minutes) | Holdout RMSE (minutes) |
|:------|----------------------:|-----------------------:|
| Baseline decision tree | 2,162.50 | 8,726.81 |
| Training-median reference | 2,171.65 | 8,767.68 |

**Model assessment:** This is **not a strong model**. Its holdout MAE of **2,162.50 minutes (~36.0 hours)** improves on the constant 900-minute median predictor by only **0.42%**, and its much larger RMSE of **8,726.81 minutes (~145.4 hours)** shows severe errors on rare prolonged blackouts. Knowing only state and month omits time-of-day, day-of-week, multi-year, and broader regional-climate context, leaving clear room for feature engineering and model tuning.

---

## Final Model

Our final model is a **`RandomForestRegressor`** with absolute-error splits (`criterion='absolute_error'`). Averaging many trees captures nonlinear interactions while reducing the variance of a single decision tree. Its raw inputs are strictly onset-known: `U.S._STATE`, `MONTH`, static `CLIMATE.REGION`, and `OUTAGE.START`. We continue to exclude restoration timestamps, confirmed cause, customer counts, and annual outcome summaries.

We engineered new features from `OUTAGE.START` and `MONTH` motivated by the outage data-generating process (not just observed test-set improvement):
- **Start hour (`START.HOUR`) and cyclic `HOUR.SIN` / `HOUR.COS`:** Grid load, storm patterns, and utility crew dispatch schedules vary across the day, and sine/cosine encoding keeps 23:59 adjacent to 00:00.
- **Weekday (`START.WEEKDAY`) and weekend indicator (`IS.WEEKEND`):** Commercial demand and utility staffing differ between weekdays and weekends.
- **Cyclic month (`MONTH.SIN`, `MONTH.COS`):** Seasonal weather cycles wrap smoothly from December into January.
- **Start year (`START.YEAR`):** Captures multi-year shifts in infrastructure and reporting practices within the training period (while recognizing trees cannot extrapolate trends past training years).
- **Geographic climate region (`CLIMATE.REGION`):** Supplies broader regional weather/grid context beyond individual state counts.

After feature generation, the model uses **4 nominal categorical features** (`U.S._STATE`, `MONTH`, `CLIMATE.REGION`, `START.WEEKDAY`), **7 quantitative/binary engineered features**, and **0 ordinal features**. A single `sklearn` `Pipeline` (`FunctionTransformer` → `ColumnTransformer` with mode imputation + one-hot encoding for nominal columns and median imputation for numeric columns → `RandomForestRegressor`) fits every preprocessing step strictly inside each training fold.

We performed a `GridSearchCV` search over **12 hyperparameter combinations** using **4 expanding-window chronological `TimeSeriesSplit` folds** on the original 1,219 training events: `max_depth` in `[4, 8, None]`, `min_samples_leaf` in `[5, 20]`, and `n_estimators` in `[80, 160]` (controlling tree complexity and ensemble stability, with `max_features=0.8` and `random_state=80`). Selecting the lowest mean validation MAE and refitting on all 1,219 training events yielded **`max_depth=4`, `min_samples_leaf=5`, and `n_estimators=80`** (mean CV MAE: **2,244.48 minutes**).

| Model | Holdout MAE (minutes) | Holdout RMSE (minutes) |
|:------|----------------------:|-----------------------:|
| Training-median reference | 2,171.65 | 8,767.68 |
| Baseline decision tree | 2,162.50 | 8,726.81 |
| Final random forest | 2,141.84 | 8,710.92 |

On the **exact same 257-event chronological holdout (2014–July 2016)**, the final random forest reduces holdout MAE to **2,141.84 minutes** (**0.96% improvement** over the baseline) and also lowers RMSE to **8,710.92 minutes**. This improvement is modest—typical absolute errors remain around 35.7 hours, and rare prolonged outages continue to drive high RMSE—reflecting how difficult it is to forecast exact outage length from onset metadata alone. Features and hyperparameters were selected exclusively on training folds, though because Checkpoint 2 already reported baseline holdout performance, this holdout is a reused historical evaluation set rather than a fresh external sample.

<iframe src="assets/model_comparison.html" width="800" height="550" frameborder="0"></iframe>

---

## Fairness Analysis

We asked whether the fitted final model performs worse for **summer-onset outages (June–August)** than for **other-month outages**. Summer demand and weather make this a relevant reliability comparison. We specified the groups and direction before calculating group errors and used only onset dates to define membership. This is event-group performance fairness, not a demographic discrimination analysis.

Our metric is **RMSE in minutes**, which emphasizes large prediction errors. The null is that squared-error distributions are exchangeable between the two groups, implying equal population RMSE. The alternative is higher summer RMSE. Our statistic is summer RMSE minus other-month RMSE, so larger values support the alternative. With the final model, actual values, and predictions fixed, we shuffled group labels 10,000 times (seed 83), preserving group sizes. We used a corrected right-tail p-value and significance level 0.05; the model was never refitted during permutation.

| Group | Holdout events | RMSE (minutes) |
|:------|---------------:|---------------:|
| Summer | 67 | 1,949.17 |
| Other months | 190 | 10,064.70 |

The observed difference is **-8,115.53 minutes**, with **p = 0.896410**. We fail to reject the null: there is insufficient evidence that summer RMSE is higher. Summer RMSE is actually lower in these records. The prespecified one-sided result does **not** establish equal performance or rule out disparities in the opposite direction or for other groups.

<iframe src="assets/fairness_permutation.html" width="800" height="550" frameborder="0"></iframe>

Shared storms, selective reporting, temporal shift, and extreme-duration events can affect exchangeability and make RMSE unstable. This comparison does not identify the cause of any disparity or establish that the model is fair in every sense. Independent incident data and additional prespecified comparisons would strengthen the evaluation.

---

## Sources

- [Purdue power-outages dataset](https://engineering.purdue.edu/LASCI/research-data/outages/outagerisks)
- [Dataset description](https://dsc80.com/proj04/power-outages)
- [Project instructions](https://dsc80.com/proj04/)
