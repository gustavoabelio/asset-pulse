# AssetPulse · FD001 Random Forest candidate

**Status · Trained on development data.** The Git freeze, registry version,
single final evaluation and promotion are pending. The
[candidate manifest](../evaluations/candidate.json) identifies the local
MLflow model, fitted configuration, training engines and 24 policy settings.
The [ledger](../evaluations/ledger.json) records use of the two final datasets.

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

## Training and evidence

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

## Maintenance simulation

For each of the 24 predefined settings, fit policies to the selected trial's
progressive development predictions. Each engine's forecasts come from a
model fitted on other engines. Use the same grids and tie-breakers as M5.
Preventive maintenance tunes an interval. Predictive maintenance tunes a
threshold and how many consecutive readings must fall below it. Both may
choose never to intervene.

With failure assumed to cost ten planned replacements and a ten-cycle lead
time, the chosen preventive interval is 125 cycles. Predictive maintenance
triggers on the first estimate strictly below 21 cycles. An intervention
scheduled at or after failure counts as a failure. The eventual comparison
uses cost per operated cycle against the cheaper of corrective and preventive
maintenance, with paired engine intervals.

## Limitations

- FD001 simulates one failure mode with clean measurements. Widely varying
  lifetimes can favour a predictive policy over a fixed interval.
- The simulator observes one life per engine and no behaviour following an
  intervention. All costs are hypothetical. Savings cannot establish real
  financial returns.
- The reserved sample contains only 20 engines. A few failures can materially
  change the estimated cost and its confidence interval.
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

Once the owner commits the code and manifest and tags that exact commit
`candidate-v1-frozen`, the command
`uv run --locked python -m assetpulse.evaluation.freeze` verifies the
source, saved model and warm-up prediction and registers a concrete version.
Registration has no access to held-out outcomes.

The separate [final job](../src/assetpulse/evaluation/final.py) consumes
the single look. It records access before opening outcomes, including if
execution later fails. It keeps individual predictions local and publishes
aggregate results in a new run-specific file under `evaluations/results/`.
Only a first evaluation can promote the verified version to `champion`.
Any explicitly allowed reuse must carry the exhausted-set warning.
