# FD001 · Model comparison on development engines

**Random Forest advances to final tuning.** XGBoost had the lowest mean
test-like RMSE against capped remaining useful life (RUL), 9.95 cycles.
Its standard error across the five folds was 0.397 cycles. The one-standard-error
rule admits models up to 10.35 cycles. Random Forest qualified at 10.17 and
comes first among the two finalists in the fixed preference order.

The paired difference (Random Forest minus XGBoost) was +0.22 cycles
[−0.09, +0.49]. The interval includes zero, so there is **no detectable
difference** on this measure. The preference rule determines the choice.
Final tuning and the one-time evaluation of the reserved and official test
sets remain pending.

## Reproduce the choice

With the [five saved fold scores](../evaluations/m5_scores.csv), run from
the repository root. The command needs no raw data or model training.

```bash
source .env.example
uv run --locked python -m assetpulse.evaluation.comparison --replay evaluations/m5_scores.csv
```

To repeat the full CPU experiment with the verified [M1 training file](eda_findings.md),
run the first command below. Use the printed Stage A directory in place
of `RUN_ID` for both subsequent commands. They use saved predictions.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python -m assetpulse.evaluation.comparison
uv run --locked python -m assetpulse.evaluation.comparison --replay artifacts/m5/RUN_ID
uv run --locked python -m assetpulse.evaluation.comparison_report artifacts/m5/RUN_ID
```

## Setting the training target

Default XGBoost used the same 952 sampled points with **true RUL ≤ 100**
for each cap. The gap between 125 and 100 was 4.88 cycles [3.62, 5.94],
above the 0.65-cycle standard error at 100. The training target therefore
became `min(true RUL, 100)`.

| Cap in cycles | Mean fold RMSE against true RUL, cycles [95% interval] |
| ---: | ---: |
| 100 | 12.43 [11.36, 13.39] |
| 125 | 17.31 [15.52, 18.80] |
| 130 | 18.22 [16.45, 19.65] |
| 150 | 20.93 [18.72, 22.68] |

On all 1,600 sampled points, adding age to the 77 sensor features changed
capped RMSE by −0.34 cycles [−0.68, +0.02]. There was no detectable
difference. The three eligible families use the sensor features alone.

## Test-like errors

All results below use the same 80 development engines, with 20 distinct
truncations per engine. Errors are in cycles, with 95% paired engine
bootstrap intervals for comparisons. Lower errors are better.

| Model | MAE true | RMSE true | MAE capped | RMSE capped |
| --- | ---: | ---: | ---: | ---: |
| Constant | 48.06 [43.83, 52.70] | 61.22 [54.85, 67.16] | 28.43 [27.86, 29.03] | 32.40 [31.72, 33.11] |
| Cycle only | 37.55 [33.11, 42.57] | 50.10 [42.68, 56.52] | 18.35 [17.00, 19.73] | 24.04 [22.29, 25.61] |
| Linear Regression | 27.99 [24.11, 32.20] | 42.26 [35.48, 47.87] | 10.42 [9.91, 10.97] | 12.89 [12.24, 13.53] |
| Random Forest | 26.76 [22.78, 31.00] | 42.54 [35.62, 48.32] | 7.14 [6.46, 7.84] | 10.17 [9.22, 11.01] |
| XGBoost | 26.36 [22.39, 30.60] | 42.14 [35.20, 47.88] | 6.80 [6.24, 7.40] | 9.95 [9.16, 10.72] |

Random Forest reduced capped RMSE by 2.72 cycles [1.84, 3.62] relative
to Linear Regression. Early in life the cap limits what can be inferred.
The true-RUL MAE of 26.76 cycles exceeds the provisional M4 linear result
of 25.42 at cap 125. Comparing capped errors across different caps would
change the target.

### Finalist diagnostics

These diagnostics pool observations within each seed and average the
resulting metrics. Bias is prediction minus true RUL. Positive bias means
overestimating the time available for maintenance.

| Test-like diagnostic | Random Forest | XGBoost |
| --- | ---: | ---: |
| R² against true / capped RUL | 0.45 / 0.90 | 0.46 / 0.91 |
| Bias against true RUL, cycles | −19.09 | −18.98 |
| NASA penalty per sample, mean / median | 49,090.64 / 2.36 | 46,456.02 / 2.16 |
| True RUL 0–25, RMSE / bias | 5.01 / +2.66 | 4.58 / +2.17 |
| True RUL 26–50, RMSE / bias | 11.66 / +5.56 | 11.32 / +4.34 |
| True RUL 51–100, RMSE / bias | 14.12 / +4.12 | 13.97 / +4.22 |
| True RUL above 100, RMSE / bias | 66.49 / −53.23 | 65.89 / −52.42 |
| Single prediction latency, median / p95 in ms | 8.26 / 14.53 | 0.20 / 1.79 |

The exponential NASA penalty is sensitive to large errors. Timings cover
64 evenly spaced sampled points per tree refit on a shared CPU during
parallel validation. They depend on machine load.

The all-cycle view covers 14,230 of 16,550 readings (85.98%). The first
29 readings per engine have no numeric forecast. All-cycle mean fold
RMSE against capped RUL was 9.92 [9.09, 10.69] for Random Forest and
9.65 [9.03, 10.30] for XGBoost. Across the 2,080 observations with at
most 25 cycles remaining, including failure, their pooled true-RUL RMSE
was 4.61 and 4.60 cycles respectively.

## Protocol v1 decisions fixed before Stage A

The [timing check](../evaluations/m5_budget.json) projects 49.6 minutes for the
511 tree fits through Stage B, using one thread per fit and sequential timing
on synthetic data. The three-hour rule keeps **30 trials per family per fold**.
The timing command is `uv run --locked python -m assetpulse.evaluation.search`.
An existing record takes precedence on every subsequent run.

- Keep the [M4 assignment, truncations, warm-up and raw predictions](baselines.md).
  For default XGBoost comparisons use seed 31415. Start without cycle.
  Compare caps 100, 125, 130 and 150 by mean fold test-like RMSE on true RUL
  up to 100. As in §7, use the lowest mean's sample standard error over five
  folds. Keep 125 unless its gap exceeds this error. Break exact ties for the
  lowest mean by smaller cap.
- At the chosen cap, add cycle only if the paired 95% interval for the
  change in test-like capped RMSE (with cycle minus without) is strictly
  negative. Refit sensor selection and scaling inside each training partition.
- Within each outer training fold hold out 20% of its engines stratified by
  the original lifetime quartiles, split seed 2718. Both families use the
  same inner engines and sampled cycles. Draw distinct configurations from
  the [fixed parameter grids](../src/assetpulse/evaluation/search.py) using
  seed 31415 for sampling and fitting. Minimize inner test-like capped RMSE,
  keeping the earliest trial on ties. Stop XGBoost after 20 rounds without
  improvement on those same inner points. Fix the best tree count for refits.
- Refit the winning configuration in each fold with seeds 101, 202 and 303.
  Average scores over seeds within each fold, then over folds. Fit each
  deterministic reference once per fold. For paired 95% intervals, resample
  engines together across models and seeds within folds (2,000 draws, seed
  2026). Within one standard error of the lowest mean capped test-like RMSE,
  choose Linear Regression, then Random Forest, then XGBoost. Neither age
  nor the constant is eligible. Measure single-row inference separately from
  feature preparation and I/O after warm-up.

## Economic assumptions fixed before policy evaluation

Use one planned replacement as the unit of hypothetical cost. For each
failure cost ratio in {1.2, 2, 5, 10, 20, 50} and lead time in {0, 5, 10, 20},
tune on the four other folds' saved out-of-fold forecasts and apply to the
remaining engines. The reference setting is (10, 10). Both grids include
never intervening plus 60 choices. Preventive tunes one interval (60 through
355 in steps of 5). Predictive tunes two parameters, a threshold (3 through
60 in steps of 3) and consecutive cycles (1, 3 or 5). Use strict comparisons
for both the threshold and replacement before failure.

Minimize fleet cost divided by total operated cycles. On ties prefer never
intervening, then the longest interval or the lowest threshold followed by
the longest persistence. Average seed-specific fleet rates and savings,
keeping each seed's policies separate. Compute paired intervals by resampling
80 engines together across strategies and seeds with fitted policies fixed.
Compare against the cheaper of corrective and tuned preventive. Report
crossings between adjacent tested ratios without interpolation. This
lower-variance development analysis depends on model selection. It cannot
change the chosen family or demonstrate financial returns.

## Hypothetical maintenance outcomes

At a failure cost of ten planned replacements and ten cycles of lead time,
the estimated cost reduction for Random Forest was **28.0% [2.8%, 47.2%]**
against the cheaper alternative, preventive replacement. Its share of the
possible gain relative to perfect foresight was 62.2% [7.2%, 93.0%].
XGBoost and Linear Regression both produced lower point estimates of cost
than the selected family. These diagnostics did not enter the choice.

| Forecast used by predictive policy | Cost per operated cycle [95% interval] |
| --- | ---: |
| Constant | 0.048338 [0.045892, 0.050807] |
| Cycle only | 0.017958 [0.013143, 0.023556] |
| Linear Regression | 0.005816 [0.005015, 0.007147] |
| Random Forest | 0.006358 [0.005055, 0.008036] |
| XGBoost | 0.005421 [0.004886, 0.006086] |

| Strategy | Cost per cycle | Failures | Planned replacements / failures avoided | Unused life in cycles |
| --- | ---: | ---: | ---: | ---: |
| Corrective | 0.048338 | 80 | 0 | 0 |
| Preventive | 0.008831 | 1 | 79 | 6,472 |
| Predictive with Random Forest | 0.006358 | 2.33 | 77.67 | 665.33 |
| Oracle | 0.004857 | 0 | 80 | 80 |

Fractional counts are averages across the three refits. Predictive maintenance
gave up fewer remaining cycles than preventive maintenance at the expense
of more failures. Unused life carries no additional cost.

### Sensitivity to cost ratio and lead time

Each cell is the estimated percentage reduction in cost per operated cycle
for Random Forest against the better alternative [95% interval]. The
policies were re-optimized at each setting. Negative values mean higher cost.

| Failure / planned cost | 0 cycles | 5 cycles | 10 cycles | 20 cycles |
| ---: | ---: | ---: | ---: | ---: |
| 1.2 | 13.5 [12.7, 14.2] | 14.0 [13.7, 14.3] | 13.5 [13.0, 14.0] | 11.5 [10.5, 12.4] |
| 2 | 29.4 [24.2, 33.7] | 30.5 [26.0, 34.4] | 28.2 [22.8, 32.8] | 26.0 [20.6, 30.5] |
| 5 | 40.8 [33.2, 47.8] | 41.0 [33.6, 48.2] | 34.6 [22.0, 44.8] | 34.9 [25.1, 43.7] |
| 10 | 41.2 [29.4, 52.7] | 41.4 [30.6, 52.8] | 28.0 [2.8, 47.2] | 31.7 [12.5, 46.9] |
| 20 | 45.0 [22.6, 62.8] | 45.2 [23.6, 63.0] | 20.3 [−33.5, 53.9] | 29.7 [−9.6, 55.1] |
| 50 | 52.9 [−0.8, 77.4] | 53.1 [1.4, 77.5] | 4.4 [−137.3, 64.3] | 25.6 [−76.5, 67.6] |

There was no break-even crossing against preventive maintenance on the
tested grid for any lead time. Five intervals include zero, indicating no
detectable difference for those settings. A few failures can dominate cost
when the assumed failure penalty is large.

## Evidence and limits

The local MLflow experiment records the training and reporting source
digests separately. The Stage A directory contains the inner engine IDs,
trials, fitted tree counts, timings and out-of-fold predictions for each
fold. Its reports include both evaluation views, paired differences, all
policy choices, rates, savings and crossing brackets for all five models.
Raw histories and local run artifacts stay outside Git.

FD001 has one simulated failure mode, one life per engine and widely varying
lifetimes that can disadvantage fixed intervals. The estimates condition
on the saved predictions and policies. They do not measure the uncertainty
of repeating the entire search. The 20 reserved engines and 100 official
test trajectories have no scores here. M6 must tune the chosen family
afresh before freezing a single candidate.
