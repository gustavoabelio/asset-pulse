# AssetPulse · FD001 Random Forest

**Version 1 · Evaluated on 22 December 2026.** The local MLflow alias
`champion` points to `assetpulse-fd001` version `1`. The first and only
evaluation used commit `40275f6`, tagged `candidate-v1-frozen`. The
[candidate manifest](../evaluations/candidate.json) fixes the model and
maintenance rules. The [ledger](../evaluations/ledger.json) records both
datasets under the same [final evaluation](../evaluations/results/b9ff8a5e5d1f4ab5945b02f4fd1cacd5.json).

## Final results

The model missed true remaining useful life by **13.77 cycles on average**
on 100 official engines (95% interval 11.50 to 16.24). On a separate fleet
of 20 simulated engines, the predictive policy operated for **1,402 more
cycles** than scheduled replacement at the reference setting. Both made
20 planned replacements and had zero failures. The additional operating
time reduced hypothetical cost per cycle by **35.9%** (31.1% to 40.2%).

## Intended use

Estimate remaining useful life (RUL) in operating cycles for simulated
NASA C-MAPSS FD001 engines. The forest predicts capped RUL. For example,
100 represents at least 100 cycles under this target definition. The model
cannot distinguish 120 remaining cycles from 220 at the training target.
A separate policy uses the estimates to simulate maintenance decisions.

The [shared feature code](../src/assetpulse/core/features.py) summarizes
the latest 30 readings from 11 sensors into 77 ordered features, excluding
engine age. Earlier readings have state `INSUFFICIENT_DATA`. The local
model contains the fitted standardization step and 128 regression trees.

## Training and development evidence

The [M5 comparison](comparison.md) selected Random Forest. Stage B evaluated
30 configurations from the same search space on the five recorded groups
of development engines. Each fit used 64 engines and evaluated 16 others.
The training partition alone determined sensor selection and scaling.
The lowest mean test-like capped RMSE won, with earlier trials preferred
on ties. The final fit used seed 4242 and all 14,230 eligible windows from
the 80 development engines. See the manifest for exact hyperparameters.

The table describes the selected configuration's out-of-fold predictions at
1,600 sampled cycles. These scores participated in tuning and may be optimistic.
Intervals resample engines within folds 2,000 times, conditional on the saved
predictions. All values are in operating cycles.

| Target | Mean fold MAE [95% interval] | Mean fold RMSE [95% interval] |
| --- | ---: | ---: |
| True RUL | 26.82 [22.83, 31.07] | 42.58 [35.68, 48.36] |
| RUL capped at 100 | 7.20 [6.53, 7.88] | 10.13 [9.22, 10.96] |

## Final prediction errors

The official benchmark uses just the last 30 readings of each truncated
history and one official label per engine. Complete reserved histories
support two views. The sampled view uses 20 distinct cycles before failure
per engine (400 forecasts). The full view covers 3,501 of 4,081 cycles
(85.79%). The first 29 cycles of each engine supply the history needed
for the first forecast.

Mean absolute error (MAE) measures the average size of a miss. Root mean
squared error (RMSE) gives more weight to large misses. Each cell shows
cycles and a 95% interval from 2,000 bootstrap samples of whole engines
(seed 2026). The final estimates pool observations within each fleet.

| Evaluation | MAE true | RMSE true | MAE capped at 100 | RMSE capped at 100 |
| --- | ---: | ---: | ---: | ---: |
| Official · last window | 13.77 [11.50, 16.24] | 18.24 [15.51, 20.91] | 6.98 [5.80, 8.45] | 9.88 [7.99, 11.82] |
| Reserved · sampled | 24.12 [19.27, 29.77] | 37.31 [29.13, 45.30] | 6.90 [5.48, 8.50] | 9.96 [8.06, 11.74] |
| Reserved · all eligible | 26.13 [21.07, 31.49] | 39.51 [31.15, 46.78] | 6.73 [5.70, 7.87] | 9.51 [8.15, 10.80] |

### Where the forecasts missed

Among the 19 official engines with at most 25 cycles left, the model
overestimated remaining life by 2.56 cycles on average. An optimistic
forecast can delay an intervention. For the 33 engines with more than
100 cycles left, the model underestimated remaining life by 25.42 cycles
on average. The training cap limits early-life forecasts.

| True RUL in cycles | Official engines | RMSE against true RUL | Bias against true RUL |
| --- | ---: | ---: | ---: |
| 0–25 | 19 | 5.14 | +2.56 |
| 26–50 | 14 | 10.42 | +6.82 |
| 51–100 | 34 | 13.44 | +1.09 |
| Above 100 | 33 | 27.58 | -25.42 |

Official R² was 0.807 against true RUL and 0.916 against capped RUL.
The asymmetric NASA penalty per engine had mean 4.23 and median 1.61.
Median prediction latency was 12.89 ms and p95 was 18.24 ms on the local
CPU, excluding feature construction and file access.

## Maintenance simulation

For each of 24 scenarios, the policy search used the selected trial's
out-of-fold forecasts for the 80 development engines. The search used
the same grids and tie-breakers as M5. Preventive maintenance tuned one
interval. Predictive maintenance tuned a threshold and the number of
consecutive readings below it. Both allowed the choice of never intervening.
The final simulation applied these rules unchanged to the 20 reserved engines.

With failure assumed to cost ten planned replacements and a ten-cycle lead
time, the chosen preventive interval is 125 cycles. Predictive maintenance
triggers on the first estimate strictly below 21 cycles. An intervention
scheduled at or after failure counts as a failure. The comparison uses
total fleet cost divided by total operated cycles. One planned replacement
costs one hypothetical unit. The oracle knows the simulated failure cycles
in advance and uses the cheaper of running all engines to failure or
replacing each one cycle before failure.

| Strategy | Cost per cycle [95% interval] | Operated cycles | Failures | Planned | Failures avoided | Unused cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrective | 0.049008 [0.045516, 0.052939] | 4,081 | 20 | 0 | 0 | 0 |
| Preventive | 0.008000 [0.008000, 0.008000] | 2,500 | 0 | 20 | 20 | 1,581 |
| Predictive | 0.005126 [0.004785, 0.005511] | 3,902 | 0 | 20 | 20 | 179 |
| Oracle | 0.004925 [0.004572, 0.005322] | 4,061 | 0 | 20 | 20 | 20 |

Preventive maintenance cost less per cycle than corrective maintenance,
making it the reference for the 35.9% reduction. Preventive and predictive
maintenance each cost 20 units in total. The predictive policy left 179 cycles
unused across the fleet, compared with 1,581 for preventive maintenance.
It captured 93.5% of the reduction in cost per cycle available with perfect
foresight (95% interval 92.1% to 94.8%).

### Sensitivity to the cost of failure and time needed to act

Each cell gives the percentage reduction in cost per cycle relative to the
cheaper of corrective and preventive maintenance [95% interval]. Each draw
resamples the same engines for every strategy, keeping the rules fixed.
The columns give the lead time in cycles. Each row gives the cost of a
failure relative to a planned replacement.

| Failure / planned cost | 0 cycles | 5 cycles | 10 cycles | 20 cycles |
| ---: | ---: | ---: | ---: | ---: |
| 1.2 | 14.0 [12.2, 15.0] | 14.0 [13.4, 14.6] | 13.7 [12.8, 14.4] | 11.4 [8.8, 13.7] |
| 2 | 27.7 [20.7, 34.5] | 27.8 [20.9, 34.6] | 26.9 [19.7, 33.8] | 22.1 [9.6, 31.5] |
| 5 | 36.7 [31.6, 41.1] | 36.8 [31.7, 41.2] | 35.9 [31.1, 40.2] | 34.0 [29.0, 38.5] |
| 10 | 36.7 [31.6, 41.1] | 36.8 [31.7, 41.2] | 35.9 [31.1, 40.2] | 34.0 [29.0, 38.5] |
| 20 | 36.7 [31.6, 41.1] | 36.8 [31.7, 41.2] | 35.9 [31.1, 40.2] | 34.0 [29.0, 38.5] |
| 50 | 36.7 [31.6, 41.1] | 36.8 [31.7, 41.2] | 35.9 [31.1, 40.2] | 34.0 [29.0, 38.5] |

No break-even crossing occurred at any of the four lead times over the
tested ratios. From 5 through 50 the selected rules stayed the same at
each lead time, and both policies avoided all failures. Consequently the
assumed failure penalty made no difference in those rows. At a ratio of
1.2 and a lead time of 20 cycles, three engines failed under the predictive
policy. The simulation offers no guarantee of avoiding every failure.

## Limitations

- FD001 simulates one failure mode with clean measurements. Widely varying
  lifetimes can favour a predictive policy over a fixed interval.
- The simulator observes one life per engine and no behaviour following an
  intervention. All costs are hypothetical. Savings cannot establish real
  financial returns.
- The reserved sample contains only 20 engines. The bootstrap cannot
  represent failures absent from the sample. Zero observed failures at
  the reference setting leave the risk of future failures uncertain.
- True RUL becomes known retrospectively. The data contain no natural drift
  and provide no evidence of live fleet performance or production scalability.
- Use only for studying simulated histories. Physical maintenance decisions
  require independent validation and appropriate engineering oversight.

## Local lifecycle

The development search and fit are separate commands,
`python -m assetpulse.evaluation.stage_b` and
`python -m assetpulse.evaluation.candidate`, run with `uv run --locked`.
Both preserve existing outputs. Keep the local `mlflow.db`, `mlruns/` and
`artifacts/m6/` directories together. Git contains the manifest and code.
The trained weights stay local.

Registration verified the tagged source, model digest, training assignment,
input order, scaler sample count and a warm-up prediction from a stored
development window. The candidate training run is
`1a9a90309bbf469a99f900582fc8fb2c`. The model and policy checks used
development data only.

The [final job](../src/assetpulse/evaluation/final.py) recorded run
`b9ff8a5e5d1f4ab5945b02f4fd1cacd5` in MLflow and promoted the frozen version.
Individual forecasts stay local. The aggregate record includes all 24
settings, diagnostics and intervals. Its SHA-256 is
`d8337b1b20f8cd61c9642b367b40f15c0247d22841195a970ee42a02ae943a71`.

Both FD001 evaluation sets are now exhausted. Use the saved results for
review. Any later reuse carries the label “exhausted set, not an unbiased
estimate” and cannot establish superiority for a revised model.
