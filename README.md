# When the Lights Stay Off

**By Emily Liu and Alva Huang**  
DSC 80 — Final Project, UC San Diego

---

## Introduction

Our question is: **do severe-weather outages tend to last longer than equipment-failure outages?**

We are using the Purdue power-outages dataset. It has 1,534 major U.S. outage records from January 2000 to July 2016. Long outages can affect people's daily lives, so we wanted to look at how duration differs by cause.

The main columns are `CAUSE.CATEGORY` (reported cause), `OUTAGE.DURATION` (duration in minutes), and `CUSTOMERS.AFFECTED` (reported customer count). We also use `U.S._STATE` (state), `MONTH` (calendar month), `OUTAGE.START` (derived start timestamp), and `CLIMATE.REGION` (geographic climate region) for prediction. `CLIMATE.CATEGORY` describes a cold/normal/warm climate category used in the missingness assessment.

---

## Data Cleaning and Exploratory Data Analysis

We skipped the description and units rows in the Excel file and removed an empty column. We combined the date and time columns into start and restoration timestamps. We kept zero durations and left missing values as missing.

There are 58 missing durations. We exclude these records when duration is needed. In 31 records, the reported duration differs from the timestamp interval by more than one minute. We kept the reported duration instead of replacing it.

Here are the first five cleaned records:

| Event ID | State | Cause | Duration (minutes) |
|---------:|:------|:------|-------------------:|
| 1 | Minnesota | severe weather | 3060 |
| 2 | Minnesota | intentional attack | 1 |
| 3 | Minnesota | severe weather | 3000 |
| 4 | Minnesota | severe weather | 2550 |
| 5 | Minnesota | severe weather | 1740 |

The median duration is about 11.7 hours, while the mean is about 43.8 hours. Some outages last much longer than most others. We used `log(1 + duration)` to show this range while keeping zeros.

<iframe src="assets/duration_distribution.html" width="800" height="550" frameborder="0"></iframe>

The median is 41.0 hours for severe weather and about 3.7 hours for equipment failure. There are 744 weather records and 55 equipment-failure records with observed durations.

<iframe src="assets/duration_comparison.html" width="800" height="550" frameborder="0"></iframe>

This table groups the records by cause. Fuel-supply emergencies have the longest median duration, followed by severe weather. The counts show that some groups are much smaller than others.

| Cause | Total records | Observed durations | Median hours |
|:------|--------------:|-------------------:|-------------:|
| fuel supply emergency | 51 | 38 | 66.00 |
| severe weather | 763 | 744 | 41.00 |
| public appeal | 69 | 69 | 7.58 |
| equipment failure | 60 | 55 | 3.68 |
| system operability disruption | 127 | 123 | 3.58 |
| islanding | 46 | 44 | 1.29 |
| intentional attack | 418 | 403 | 0.93 |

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

**Null hypothesis:** Duration has the same distribution for severe-weather and equipment-failure outages.

**Alternative hypothesis:** Severe-weather outages have a larger mean `log(1 + duration in minutes)`.

The log transformation reduces the influence of extreme durations while retaining zeros. Our statistic is the weather-group mean `log(1 + duration)` minus the equipment-failure-group mean. We used a one-sided permutation test with 10,000 shuffles and a significance level of 0.05. Missing durations were excluded, and zeros were kept.

The observed statistic was **2.082619**. None of the shuffled statistics was as large, giving a corrected p-value of **1/10,001**, or about **0.000100**. We reject the null under the test's assumptions. This supports an association with higher mean log-transformed duration for weather outages, but it does not show causation. Differences in location, year, or reporting could also matter.

<iframe src="assets/hypothesis_permutation.html" width="800" height="550" frameborder="0"></iframe>

---

## Framing a Prediction Problem

We want to predict `OUTAGE.DURATION` in minutes when an outage is first reported. This is a regression problem. We chose `OUTAGE.DURATION` as our response variable because it directly extends our central question about outage length and helps utilities and households plan crew staging and backup power at the onset of a major outage. We use information known at the start, such as state and month. We leave out restoration information, confirmed cause, and final impact totals.

We use MAE because it measures absolute prediction error in minutes and is less dominated by rare extreme outages than RMSE. We also report RMSE to show the effect of large errors; it is the metric for our seasonal fairness analysis.

---

## Baseline Model

Our baseline is a decision-tree regressor using state (`U.S._STATE`) and starting month (`MONTH`). Before one-hot encoding, the model uses **two nominal categorical features, zero quantitative features, and zero ordinal features**. One sklearn Pipeline fills missing inputs with the training mode, applies one-hot encoding, and fits the tree. The tree uses absolute-error splits, a maximum depth of 3, and at least 20 training records per leaf.

We trained on 1,219 records from 2000–2013 and tested on 257 records from 2014–July 2016. All preprocessing was fitted on the training data only. We also compared the tree with a model that always predicts the training median of 900 minutes.

| Model | MAE (minutes) | RMSE (minutes) |
|:------|--------------:|---------------:|
| Baseline tree | 2162.50 | 8726.81 |
| Training-median model | 2171.65 | 8767.68 |

The tree's MAE is only 0.42% lower than the median model's. This is a weak baseline, so there is room to improve.

---

## Final Model

Our final model is a **random-forest regressor** with absolute-error splits. Averaging trees allows nonlinear interactions while reducing the variation of an individual tree. Its raw inputs are state, month, geographic climate region, and the outage start timestamp. All are available at onset; climate region is a static location attribute. We exclude restoration information, confirmed cause, customer counts, and annual outcome summaries.

We engineered start hour and weekday because repair mobilization, demand, and staffing may vary by time of day and day of week. We also added a weekend indicator, start year, and sine/cosine encodings of hour and month. Cyclic encodings keep midnight close to the previous hour and December close to January. Year can describe historical shifts, although a tree cannot extrapolate a trend beyond training years. These choices are motivated by the event-generating process, not just by observed test-set improvement.

State, month, climate region, and weekday are nominal categories. The other seven derived columns are quantitative or binary. A single sklearn Pipeline generates features, fills missing categories with training modes, one-hot encodes them, imputes numeric medians, and fits the forest. Every preprocessing operation is fitted separately inside each training fold.

We searched 12 settings using four expanding-window chronological validation folds of the original 1,219 training events. Maximum depth was chosen from 4, 8, or unlimited; minimum leaf size from 5 or 20; and tree count from 80 or 160. These control complexity and ensemble stability. We fixed the feature-sampling fraction at 0.8 and random seed at 80, chose the smallest mean validation MAE, and refitted on all training events. The winning model uses **depth 4, minimum leaf size 5, and 80 trees**, with mean validation MAE 2,244.48 minutes.

| Model | Holdout MAE (minutes) | Holdout RMSE (minutes) |
|:------|----------------------:|-----------------------:|
| Training-median reference | 2,171.65 | 8,767.68 |
| Baseline decision tree | 2,162.50 | 8,726.81 |
| Final random forest | 2,141.84 | 8,710.92 |

The final model reduces MAE by **0.96%** relative to the baseline on exactly the same 257 held-out events from 2014–July 2016. This is a small improvement: typical absolute errors still average about 35.7 hours, and rare long outages drive much larger RMSE. We selected features and settings using training data, not these scores. Checkpoint 2 had already reported baseline performance on this holdout, so it is a reused historical evaluation set, not a new external validation sample.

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
