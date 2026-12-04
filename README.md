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
| `CLIMATE.REGION`, `NERC.REGION` | Static U.S. geographic climate region and electric grid reliability region; used as onset-known regional features in the final model. |
| `CLIMATE.CATEGORY` | Broad cold/normal/warm climate episode classification; used in the missingness dependency analysis and EDA pivot table. |
| `POPPCT_URBAN`, `PCT_WATER_TOT` | Static 2010 Census state urban-population share and water-area share; used as onset-known geographic features and to define rural vs. urban groups in the fairness analysis. |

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

**Time-of-prediction justification:** To prevent data leakage, we train only on attributes available at outage onset: location (`U.S._STATE`), onset calendar month (`MONTH`), static geographic climate region (`CLIMATE.REGION`), grid reliability region (`NERC.REGION`), static 2010 Census state geography (`POPPCT_URBAN`, `PCT_WATER_TOT`), and the onset timestamp (`OUTAGE.START`). We explicitly exclude `OUTAGE.RESTORATION` and duration-derived columns (known only after power returns), confirmed `CAUSE.CATEGORY` (often finalized only after post-incident utility investigation), `CUSTOMERS.AFFECTED` and demand loss (final impact totals aggregated after the outage), and annual economic/consumption summaries (whose historical availability at the exact onset time is unverified).

**Evaluation metric:** We evaluate models primarily with **Mean Absolute Error (MAE, in minutes)** because it expresses typical error directly in interpretable minutes and is far less dominated by a few multi-week outliers than **RMSE** or **R²**, both of which square large residuals. We also report **RMSE** to monitor performance on extreme tail durations and use RMSE for our Step 8 rural-vs.-urban fairness analysis.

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

### Feature Engineering (DGP Motivation)

Building strictly on onset-known inputs (`U.S._STATE`, `MONTH`, `CLIMATE.REGION`, `NERC.REGION`, `OUTAGE.START`, `POPPCT_URBAN`, and `PCT_WATER_TOT`), we engineered eight additional features inside a single `sklearn` `Pipeline`:

- **Start hour (`START.HOUR`) and cyclic `HOUR.SIN` / `HOUR.COS`:** Grid load, storm development, and utility crew dispatch schedules vary across the day, and sine/cosine encoding keeps 23:59 adjacent to 00:00.
- **Weekday (`START.WEEKDAY`) and weekend indicator (`IS.WEEKEND`):** Commercial demand and utility staffing differ between weekdays and weekends.
- **Cyclic month (`MONTH.SIN`, `MONTH.COS`):** Seasonal weather cycles wrap smoothly from December into January.
- **Start year (`START.YEAR`):** Captures multi-year shifts in grid infrastructure and reporting practices within the training period.
- **Regional & static geographic context (`CLIMATE.REGION`, `NERC.REGION`, `POPPCT_URBAN`, `PCT_WATER_TOT`):** Electric grid reliability boundaries, state urbanization (reflecting line density and crew travel distances), and water-body share (coastal/lake-effect storm exposure) are static location attributes known immediately at onset.

After feature generation, the pipeline uses **5 nominal categorical features** (`U.S._STATE`, `MONTH`, `CLIMATE.REGION`, `NERC.REGION`, `START.WEEKDAY`), **9 quantitative/binary features** (imputed with training medians and scaled with `StandardScaler` so kernel and linear models are not distorted by feature magnitudes), and **0 ordinal features**. We continue to exclude restoration timestamps, confirmed cause, customer counts, and annual outcome summaries.

### Model Comparison & Hyperparameter Tuning

Because Step 2 showed `OUTAGE.DURATION` is heavily right-skewed (median 11.7 h vs. mean 43.8 h), we compared **seven candidate models across five distinct families** (`Ridge`, `Lasso`, `RandomForestRegressor`, `GradientBoostingRegressor`, and RBF `SVR`) on **4 expanding-window chronological `TimeSeriesSplit` folds** of the 1,219 training events, testing both raw minutes and a `TransformedTargetRegressor` that fits in `log(1 + duration)` space and transforms predictions back to nonnegative minutes:

| Candidate model (single `Pipeline`) | 4-Fold Train CV MAE (minutes) | CV MAE SD |
|:------------------------------------|------------------------------:|----------:|
| **SVR (RBF, `log1p` target)** | **2,082.86** | 726.94 |
| GradientBoosting (`log1p` target) | 2,106.92 | 699.51 |
| RandomForest (`log1p` target) | 2,113.42 | 679.25 |
| Lasso (`log1p` target) | 2,182.04 | 765.47 |
| Ridge (`log1p` target) | 2,194.80 | 805.25 |
| RandomForest (`absolute_error`, direct) | 2,276.00 | 682.91 |
| Ridge (direct minutes) | 3,212.53 | 861.49 |

Transforming the target with `log(1 + duration)` substantially improved every model family by preventing rare multi-week outages from dominating the fit, and **RBF `SVR` with `log1p` target transformation** led training CV. We then ran a 36-combination `GridSearchCV` (using the same 4 training-only `TimeSeriesSplit` folds) tuning `C` in `[0.5, 1.0, 2.0, 5.0]`, `epsilon` in `[0.1, 0.25, 0.5]`, and `gamma` in `['scale', 0.03, 0.1]`. The winning **Final Model** uses **`C = 2.0`, `epsilon = 0.1`, and `gamma = 0.03`** (mean CV MAE: **2,064.33 minutes**), refitted on all 1,219 training events inside a single `sklearn` `Pipeline`.

### Performance Comparison vs. Baseline

| Model | Holdout MAE (minutes) | Holdout RMSE (minutes) |
|:------|----------------------:|-----------------------:|
| Training-median reference | 2,171.65 | 8,767.68 |
| Baseline decision tree | 2,162.50 | 8,726.81 |
| **Final log-target RBF SVR** | **1,961.11** | **8,845.74** |

On the **exact same 257-event chronological holdout (2014–July 2016)**, our final log-target RBF SVR achieves a training MAE of **1,920.79 minutes** and reduces unseen holdout MAE from **2,162.50** to **1,961.11 minutes** (~32.7 hours)—a **201.39-minute (9.31%) improvement** over the baseline decision tree and a **9.69% improvement** over the training-median reference. Holdout RMSE is slightly higher (`8,845.74` vs. `8,726.81` min) because fitting in `log(1 + duration)` space prioritizes accurate forecasts for typical outages rather than chasing rare multi-week squared-error outliers. Features and hyperparameters were selected strictly on training folds, though because Checkpoint 2 previously reported baseline holdout performance, this holdout is a reused historical evaluation set rather than a fresh external sample.

<iframe src="assets/model_comparison.html" width="800" height="550" frameborder="0"></iframe>

---

## Fairness Analysis

We asked whether our fitted Final Model performs worse (higher prediction error) for outages in **more-rural states** than for outages in **more-urban states**. Rural grids often involve longer distribution lines and sparser crew coverage, making geographic parity an important reliability-equity check. Using `sklearn.preprocessing.Binarizer` with a `75%` threshold on the static 2010 Census urban-population share (`POPPCT_URBAN`), we split the 257 unseen holdout events into two groups defined strictly from geographic metadata (never from model errors):

- **Group X (More-rural / less-urbanized states):** States with `POPPCT_URBAN <= 75%` (`n = 90` holdout events).
- **Group Y (More-urban states):** States with `POPPCT_URBAN > 75%` (`n = 167` holdout events).
- **Evaluation metric:** **RMSE in minutes** (a regression metric emphasizing large prediction errors).
- **Null Hypothesis:** Our model is fair. Its RMSE for more-rural states (Group X) and more-urban states (Group Y) are roughly the same, and any observed difference is due to random chance.
- **Alternative Hypothesis:** Our model is unfair. Its RMSE for more-rural states (Group X) is higher (worse) than its RMSE for more-urban states (Group Y).
- **Test statistic:** `RMSE(Group X) − RMSE(Group Y)` (larger positive values favor the alternative).
- **Significance level:** α = 0.05.
- **Permutation procedure:** Keeping our final fitted Step 7 model, true durations, and holdout predictions completely fixed (never refitting or modifying the model), we shuffled the Group X / Group Y labels 10,000 times (`seed = 83`), preserving group sizes, and computed the corrected right-tail Monte Carlo p-value.

| Group | Definition | Holdout events | RMSE (minutes) |
|:------|:-----------|---------------:|---------------:|
| **Group X (More-rural states)** | `POPPCT_URBAN <= 75%` | 90 | 11,847.18 |
| **Group Y (More-urban states)** | `POPPCT_URBAN > 75%` | 167 | 6,691.44 |

The observed test statistic is **+5,155.74 minutes**, with a one-sided permutation **p-value of 0.252075** (`>= 0.05`). We **fail to reject the null hypothesis**: although sample RMSE is higher in more-rural states, a handful of extreme multi-week outages create large variance across permutations (visible as the multimodal clusters below), so there is insufficient statistical evidence to conclude that our model performs systematically worse for more-rural states. Consistent with statistical testing principles, failing to reject does **not** prove the model is fair in every sense or rule out real disparities on larger or newer datasets.

<iframe src="assets/fairness_permutation.html" width="800" height="550" frameborder="0"></iframe>

Shared multi-state storms, selective outage reporting, and extreme-duration outliers can weaken row-exchangeability assumptions and inflate RMSE variability. Evaluating on newer outage records and testing additional prespecified subgroups (e.g., by climate region or NERC grid region) would strengthen future fairness audits.

---

## Sources

- [Purdue power-outages dataset](https://engineering.purdue.edu/LASCI/research-data/outages/outagerisks)
- [Dataset description](https://dsc80.com/proj04/power-outages)
- [Project instructions](https://dsc80.com/proj04/)
