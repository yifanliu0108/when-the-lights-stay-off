**By Emily Liu and Alva Huang**  
DSC 80 - Final Project, UC San Diego

---

## Introduction

**Do severe-weather outages tend to last longer than equipment-failure outages?**

We study the Purdue LASCI dataset of major reported power outages in the continental
United States from January 2000 through July 2016. It has **1,534 records and 56 source
columns**, after removing an empty formatting column. Each record describes an outage
affecting a state. It does not represent every household interruption.

Outage duration matters because a short interruption and a multi-day blackout need
different backup-power plans and repair work. Comparing reported causes helps us
understand which recorded events tend to last longer.

These are the main columns used in our project:

| Column | Meaning and use |
| --- | --- |
| `OBS` | Event identifier used to check for duplicate records. |
| `CAUSE.CATEGORY` | Reported cause; defines our weather and equipment-failure groups. |
| `OUTAGE.DURATION` | Duration in minutes; the outcome we study and predict. |
| `OUTAGE.START.DATE`, `OUTAGE.START.TIME` | Combined into the start timestamp `OUTAGE.START`. |
| `OUTAGE.RESTORATION.DATE`, `OUTAGE.RESTORATION.TIME` | Combined into `OUTAGE.RESTORATION` to check reported duration. |
| `CUSTOMERS.AFFECTED` | Reported customer count; used in EDA and missingness tests. |
| `U.S._STATE`, `MONTH` | State and start month; our two baseline inputs. |
| `CLIMATE.REGION`, `NERC.REGION` | Climate and grid reliability regions; extra final-model inputs. |
| `CLIMATE.CATEGORY` | Cold, normal, or warm climate episode; used in missingness testing and a pivot table. |
| `POPPCT_URBAN` | State urban-population percentage; used only to group later test events for fairness analysis. |

## Data Cleaning and Exploratory Data Analysis

### Data Cleaning

We first checked the Excel worksheet. Rows 1-5 contain notes, row 6 contains column
names, and row 7 contains units. We used row 6 as the header, skipped row 7, and
removed the empty `variables` column. All 1,534 event IDs are present and unique.

We treated blank strings as missing, converted the numeric fields we use to numbers,
and checked for negative durations and customer counts. We found no invalid numeric
values in those fields. We also removed extra spaces and standardized cause labels.

We combined the date/time pairs into `OUTAGE.START` and `OUTAGE.RESTORATION`.
A missing time stays missing instead of becoming midnight, which would invent a
start hour. We did not assign time zones because the source does not provide them.

There are **58 missing durations, 78 zero-minute durations, and 443 missing customer
counts**. We kept zeros because brief events or limited reporting precision could
explain them; we do not have enough evidence to recode them as missing. We never
filled unknown durations or counts with zero. In **31 records**, reported duration
differs from the timestamp interval by more than one minute. We kept the reported
duration consistently rather than replacing it without a clear reason.

Here are the first five cleaned records, showing the columns most relevant to cleaning:

|   OBS | U.S._STATE   | CAUSE.CATEGORY     | OUTAGE.START        | OUTAGE.RESTORATION   |   OUTAGE.DURATION |
|------:|:-------------|:-------------------|:--------------------|:---------------------|------------------:|
|     1 | Minnesota    | severe weather     | 2011-07-01 17:00:00 | 2011-07-03 20:00:00  |              3060 |
|     2 | Minnesota    | intentional attack | 2014-05-11 18:38:00 | 2014-05-11 18:39:00  |                 1 |
|     3 | Minnesota    | severe weather     | 2010-10-26 20:00:00 | 2010-10-28 22:00:00  |              3000 |
|     4 | Minnesota    | severe weather     | 2012-06-19 04:30:00 | 2012-06-20 23:00:00  |              2550 |
|     5 | Minnesota    | severe weather     | 2015-07-18 02:00:00 | 2015-07-19 07:00:00  |              1740 |

### Univariate Analysis

Among **1,476 records with observed durations**, the median is **11.7 hours** and the
mean is **43.8 hours**. A few very long outages pull the mean upward; plotting
`log(1 + duration in minutes)` makes the rest of the distribution easier to see
without removing those events or the reported zeros.

<iframe src="assets/duration_distribution.html" title="Distribution of reported outage duration" width="800" height="550" frameborder="0" loading="lazy" style="display:block;width:100%;max-width:800px;border:0;"></iframe>

### Bivariate Analysis

Severe-weather outages have a median duration of **41.0 hours**, compared with
**3.7 hours** for equipment failure (**744 and 55 observed events**, respectively).
The middle 50% intervals (**14.5-82.0 versus 1.9-11.7 hours**) do not overlap,
although both groups have long outliers and overlapping full ranges.

<iframe src="assets/duration_comparison.html" title="Outage duration by reported cause" width="800" height="550" frameborder="0" loading="lazy" style="display:block;width:100%;max-width:800px;border:0;"></iframe>

### Interesting Aggregates

We grouped all records by cause to compare frequency, missing durations, and duration
summaries. Fuel-supply emergencies have the highest median (**66.00 hours**) but only
51 records, with 13 missing durations. Severe weather is much more common (**763
records, 49.7%**) and has the second-highest median (**41.00 hours**), about **11.1 times**
the equipment-failure median (**3.68 hours**).

| Cause                         |   Total records |   Observed durations |   Median hours |   Mean hours |   Missing durations |
|:------------------------------|----------------:|---------------------:|---------------:|-------------:|--------------------:|
| fuel supply emergency         |              51 |                   38 |          66.00 |       224.73 |                  13 |
| severe weather                |             763 |                  744 |          41.00 |        64.73 |                  19 |
| public appeal                 |              69 |                   69 |           7.58 |        24.47 |                   0 |
| equipment failure             |              60 |                   55 |           3.68 |        30.28 |                   5 |
| system operability disruption |             127 |                  123 |           3.58 |        12.15 |                   4 |
| islanding                     |              46 |                   44 |           1.29 |         3.34 |                   2 |
| intentional attack            |             418 |                  403 |           0.93 |         7.17 |                  15 |

Means exceed medians in every group. This shows why extreme durations matter and
supports using a log transformation for our hypothesis test and MAE for prediction.
These comparisons describe the recorded major outages, rather than proving which
cause drives every U.S. blackout.

We also compared median hours within each climate category:

| Cause                         |   cold |   normal |   warm |
|:------------------------------|-------:|---------:|-------:|
| fuel supply emergency         | 132.75 |    48.00 | 311.95 |
| severe weather                |  38.66 |    41.85 |  42.00 |
| public appeal                 |  18.21 |     8.25 |   5.00 |
| equipment failure             |   3.03 |     3.58 |   7.46 |
| system operability disruption |   3.57 |     3.73 |   3.29 |
| islanding                     |   3.22 |     0.53 |   1.31 |
| intentional attack            |   1.53 |     0.25 |   1.22 |

Weather-outage medians stay between **38.66 and 42.00 hours** across the three
categories. Within each category, they are about **5.6-12.7 times as long** as
equipment-failure medians. The difference appears across all three categories,
rather than only one.

## Assessment of Missingness

`CUSTOMERS.AFFECTED` is missing in **443 of 1,534 records (28.9%)**. This could be
**NMAR**: the missingness could depend on the customer count itself, even after
accounting for other recorded information. Small events might be logged without
precise counts, while very large, scattered events might be hard to count. These
are possible explanations, not conclusions we can establish from the data.

Utility logs, reporting rules, and whether an estimate was requested could help
explain missing counts. If this information explained the missingness, a **MAR**
assumption would be more reasonable.

We tested customer-count missingness against **reported cause** and **climate category**.
For each test, the **null** is independence between missingness and that column.
The **alternative** is that its category distribution differs between missing-count
and observed-count records. Our statistic is **total variation distance (TVD)**,
where larger values mean larger differences.

We shuffled missingness labels **10,000 times** and used corrected right-tail
p-values: `(1 + extreme shuffles) / 10001`. To keep an overall significance level
of **0.05** across two tests, we used a Bonferroni cutoff of **0.025 per test**.

| Compared column | Records | TVD | p-value | Decision at 0.025 |
| --- | --- | --- | --- | --- |
| Reported cause | 1,534 | 0.557434 | 0.000100 | Reject independence |
| Climate category | 1,525 | 0.035306 | 0.357164 | Fail to reject independence |

Missing counts are strongly related to cause: **46 of 763 weather records (6.0%)**
and **44 of 51 fuel-supply emergencies (86.3%)** lack counts. This makes completely
random missingness (**MCAR**) unlikely across the dataset.

<iframe src="assets/missingness_by_cause.html" title="Missing customer-count rates by reported cause" width="800" height="550" frameborder="0" loading="lazy" style="display:block;width:100%;max-width:800px;border:0;"></iframe>

The climate test excluded **nine records with unknown climate category**. Its
p-value gives no significant evidence of a relationship with that column. Failure
to reject does not prove independence, and neither test establishes MAR or rules
out NMAR. Shared storms and reporting practices may also affect the test assumptions.

<iframe src="assets/missingness_climate_null.html" title="Climate-category missingness permutation test" width="800" height="550" frameborder="0" loading="lazy" style="display:block;width:100%;max-width:800px;border:0;"></iframe>

The observed climate TVD falls within the range commonly produced by shuffled labels.
This agrees with the failure-to-reject decision. Missing counts are never treated as zero.

## Hypothesis Testing

- **Null hypothesis:** Reported duration has the same distribution for weather and
  equipment-failure outages. Cause labels can then be shuffled under the null.
- **Alternative hypothesis:** Weather outages have a higher mean `log(1 + duration in minutes)`.
- **Test statistic:** Weather mean log duration minus equipment-failure mean log duration.
- **Significance level:** **0.05**, using a one-sided test and **10,000 shuffles**.

We use the conventional **0.05 cutoff** to limit false positives to **5%** under the null assumptions.

We choose a one-sided statistic because our question asks whether weather outages
last longer. Logging reduces the influence of very long events while keeping valid
zeros. A permutation test avoids assuming normally distributed durations, but still
assumes shuffling labels is reasonable under the null. We exclude missing durations
and keep zeros.

The observed statistic is **2.082619**. None of the 10,000
shuffles produced a statistic as large, giving **p = 1/10,001, about 0.000100**.
We **reject the null at 0.05**, under the test assumptions. These records support
higher mean log duration for weather outages. This is not proof of causation:
location, year, shared storms, and selective reporting could affect the comparison.

<iframe src="assets/hypothesis_permutation.html" title="Permutation test comparing outage causes" width="800" height="550" frameborder="0" loading="lazy" style="display:block;width:100%;max-width:800px;border:0;"></iframe>

## Framing a Prediction Problem

We predict **`OUTAGE.DURATION` in minutes when an outage is first reported**.
This is a **regression** problem. An early estimate could help utilities plan repairs
and help households and hospitals plan backup power.

We use only location and start-time inputs: state, start month, start timestamp,
climate region, and grid reliability region. We exclude restoration information,
confirmed cause, final customer/demand-loss totals, and annual summaries whose
availability at the time is unclear. We also exclude the file's later Census
measurements from forecasting: repeating them across years does not make them
available at every historical onset. Urban share is used only for the later fairness test.

Our main metric is **mean absolute error (MAE), in minutes**. It gives an average
absolute error in familiar units and is less affected by rare extreme errors than
RMSE or R-squared. We also report **RMSE** to show the effect of large errors and use
it for the fairness comparison.

## Baseline Model

The baseline is a **decision-tree regressor** using `U.S._STATE` and `MONTH`.
Before encoding, these are **2 nominal categorical features, 0 ordinal features,
and 0 quantitative features**. We treat month as a category rather than imposing
a numerical distance between December and January.

One `sklearn Pipeline` converts inputs to category labels, fills missing values
with training modes, applies `OneHotEncoder(handle_unknown='ignore')`, and fits
the tree. Encoding produces **61 binary columns**. The tree
uses `criterion='absolute_error'`, `max_depth=3`, `min_samples_leaf=20`, and
`random_state=80`. Its limited depth and leaf size help control overfitting;
absolute-error splits match our MAE objective. These are fixed baseline settings.

We train on **1,219 events from 2000-2013** and test on **257
later events from 2014-July 2016**. We exclude 58 missing targets and keep valid
zeros. Preprocessing is learned only from training data. Training MAE is
**2,330.49 minutes**. A reference model always predicts
the training median of **900 minutes**.

| Model | Test MAE (minutes) | Test RMSE (minutes) |
| --- | --- | --- |
| Baseline decision tree | 2,162.50 | 8,726.81 |
| Training-median reference | 2,171.65 | 8,767.68 |

This is **not a strong model yet**. Its MAE of **36.0 hours**
is only **0.42% lower**
than the constant prediction. Its much larger RMSE shows large errors on some
long outages. State and month leave room for extra time and regional features.

## Final Model

### New Features

We keep state and month and add climate region, grid reliability region, and the
start timestamp. Inside the pipeline, we create **eight time features**:

- **Start hour, hour sine, and hour cosine:** demand, weather, and repair staffing
  can vary by hour. Cyclic encoding keeps late-night hours close to midnight.
- **Weekday and weekend indicator:** work schedules and demand can differ on weekends.
- **Month sine and cosine:** seasonal patterns wrap smoothly from December to January.
- **Start year:** can capture changes in reporting and grid conditions during training.

Climate and grid regions add broader location context. After feature generation,
we have **5 nominal categorical features, 7 quantitative/binary features, and
0 ordinal features**. Training modes fill missing categories before one-hot
encoding. Training medians fill missing numeric values, which are standardized
for the distance-based and regularized models. Feature generation, preprocessing,
target transformation, and model fitting are all inside one `Pipeline`.

### Model Selection and Tuning

We compare **seven configurations across five families** using **four expanding-window
chronological validation folds** within the original 1,219 training events.
Every validation period comes after its training period. The table shows mean
validation MAE and its standard deviation across folds:

| Candidate model | Validation MAE (minutes) | Fold SD |
| --- | --- | --- |
| SVR (RBF, log1p target) | 2,088.06 | 735.67 |
| GradientBoosting (log1p target) | 2,121.11 | 724.06 |
| RandomForest (log1p target) | 2,131.61 | 717.50 |
| Lasso (log1p target) | 2,133.51 | 725.41 |
| Ridge (log1p target) | 2,168.16 | 778.79 |
| RandomForest (abs_error, direct) | 2,226.65 | 681.84 |
| Ridge (direct minutes) | 3,213.34 | 863.24 |

The configurations include direct-minute and log-target models. This comparison
shows which tested configuration works best; it does not isolate the benefit of
logging for every family. Our **final model is an RBF SVR fitted to `log(1 + duration)`**,
with predictions converted back to nonnegative minutes.

RBF SVR uses a kernel to fit a smooth, nonlinear relationship between the inputs
and log duration. Errors within its epsilon band are ignored during fitting;
larger errors receive a penalty.

We use a **36-setting `GridSearchCV`** over `C` in `[0.5, 1, 2, 5]`, `epsilon`
in `[0.1, 0.25, 0.5]`, and `gamma` in `['scale', 0.03, 0.1]`. These control the
penalty for errors, the allowed error band, and how locally the kernel responds.
Selection uses training-fold MAE only. The selected settings are
**`C=1.0`, `epsilon=0.1`,
and `gamma=0.03`**, with mean validation MAE
**2,052.93 minutes**. We refit on all 1,219 training events.

### Test Performance

| Model | Test MAE (minutes) | Test RMSE (minutes) |
| --- | --- | --- |
| Training-median reference | 2,171.65 | 8,767.68 |
| Baseline decision tree | 2,162.50 | 8,726.81 |
| Final log-target SVR | 1,953.77 | 8,824.82 |

On the **same 257 later test events**, final MAE is **1,953.77
minutes (32.6 hours)**. That is a **9.65%
reduction**, or **208.72 minutes**, from
the baseline. Training MAE is **2,059.38 minutes**.
RMSE is **8,824.82 minutes**, compared with
**8,726.81** for the baseline. The metrics emphasize different
parts of the errors, so we show both rather than claiming improvement in every sense.

We used training folds to choose the model and settings. The test set was already
used for our earlier baseline evaluation, so it is a reused evaluation set,
not a fresh external dataset. Newer data would provide a stronger check.

<iframe src="assets/model_comparison.html" title="Baseline and final prediction errors" width="800" height="550" frameborder="0" loading="lazy" style="display:block;width:100%;max-width:800px;border:0;"></iframe>

## Fairness Analysis

**Does our fitted final model have larger prediction errors for events in
less-urbanized states than in more-urbanized states?** Urbanization could relate to
line density and repair travel distances, making it a useful state context to compare.

Using `Binarizer(threshold=75)`, we group the 257 test events by the state's
2010 urban-population share (`POPPCT_URBAN`):

- **Group X:** at most **75% urban**, or less-urbanized states.
- **Group Y:** above **75% urban**, or more-urbanized states.

This is a state-level comparison. It does not tell us whether a particular outage
occurred in a rural neighborhood. The Census measure groups 2014-2016 test events;
it is not an input to our forecasting model.

- **Metric:** RMSE in minutes, which emphasizes large errors.
- **Null hypothesis:** Group RMSEs are the same apart from chance. Our label-shuffle
  test also assumes squared errors are exchangeable between groups.
- **Alternative hypothesis:** RMSE is higher for Group X.
- **Statistic:** `RMSE(Group X) - RMSE(Group Y)`; larger values support the alternative.
- **Significance level:** **0.05**.
- **Procedure:** Keep the final fitted model, true durations, and predictions fixed.
  Shuffle labels **10,000 times** with seed 83, keeping group sizes fixed. Use the
  corrected right-tail p-value. We never refit or change the model during the test.

| Group | Urban share | Test events | RMSE (minutes) |
| --- | --- | --- | --- |
| X: Less-urbanized states | At most 75% | 90 | 11,807.31 |
| Y: More-urbanized states | Above 75% | 167 | 6,686.90 |

The observed difference is **+5,120.41 minutes**, with
**p = 0.252375**. **We fail to reject the null at 0.05.**
We do not have enough evidence to conclude that the model has systematically higher RMSE in less-urbanized states. This does not prove equal performance or fairness in every sense.

<iframe src="assets/fairness_permutation.html" title="Permutation test of RMSE by state urbanization" width="800" height="550" frameborder="0" loading="lazy" style="display:block;width:100%;max-width:800px;border:0;"></iframe>

A few very long outages strongly affect RMSE. Shared storms and reporting practices
may also make records less independent than the label-shuffle test assumes. These
results do not explain the cause of any disparity. Newer data and additional planned
group comparisons would give a broader picture of model performance.

## Sources

- [Purdue power-outages dataset](https://engineering.purdue.edu/LASCI/research-data/outages/outagerisks)
- [Dataset description](https://dsc80.com/proj04/power-outages/)
- [Variable dictionary](https://www.sciencedirect.com/science/article/pii/S2352340918307182)
- [Project instructions](https://dsc80.com/proj04/)
