# FD001 · First development results

How much does the sensor history tell us beyond the age of an engine?
On 80 simulated development engines, the age-only model missed the true
remaining useful life (RUL) by 35.15 cycles on average. With sensor histories,
the average miss fell to 25.42 cycles. The paired reduction was **9.72 cycles**
(95% interval 7.58 to 11.92). These are provisional M4 results under protocol v1.

## Reproduce the table

From the Git checkout root, run the following command with Python 3.12,
uv 0.13.15 and the verified FD001 training file in `data/raw/FD001/`.
Use `source .env.example` for the project-local uv installation.
For a fresh dataset, run `uv run --locked python -m assetpulse.data.fd001` once.

```bash
uv run --locked python -m assetpulse.evaluation
```

## Test-like predictions

Each cell gives the mean of five fold errors in cycles and its 95% engine
bootstrap interval. Lower values are better. MAE measures the average size
of a miss. RMSE gives larger misses more weight. True RUL counts the cycles
left until failure. Capped RUL treats any value above 125 as 125.

| Model | MAE true | RMSE true | MAE capped | RMSE capped |
| --- | ---: | ---: | ---: | ---: |
| Constant | 46.95 [43.19, 51.09] | 59.06 [53.36, 64.40] | 35.64 [34.77, 36.52] | 40.65 [39.93, 41.38] |
| Cycle Only | 35.15 [30.96, 39.72] | 46.03 [39.18, 51.88] | 23.84 [21.84, 25.96] | 29.78 [27.19, 32.07] |
| Linear Regression | 25.42 [22.43, 28.68] | 36.59 [30.79, 41.55] | 15.02 [14.18, 15.93] | 18.26 [17.25, 19.22] |

For the protocol's comparison metric, test-like capped RMSE, the paired
difference (sensors minus age) was **−11.52 cycles [−13.81, −8.96]**.
The interval excludes zero. The sensor model still made large individual
errors. In the separate all-cycle view, it predicted 86.55 cycles for
engine 1 at cycle 150. Only 42 remained in the [complete trajectory](eda_findings.md).

## How the comparison works

- The [frozen split](../splits/fd001_protocol-v1.json) assigns each development
  engine to one validation fold. Each round fits on 64 engines and predicts
  for 16 different engines. The 20 reserved engines and the official test
  set play no role in these results.
- All three models train on the same eligible cycles with capped targets.
  Constant uses the training mean. Cycle Only fits a straight line to the
  cycle index. Linear Regression uses 77 [features](../src/assetpulse/core/features.py)
  from the latest 30 readings of 11 sensors, excluding the cycle index.
  Each round repeats sensor selection and scaling on the training engines.
  Both regressions use ordinary least squares with an intercept. There is no tuning.
- The [sampler](../src/assetpulse/evaluation/baselines.py) draws 20 distinct
  cycles per engine uniformly from 30 through the cycle before failure.
  Seed `1729` and the engine ID determine each draw. All models predict at
  the same 1,600 points. The failure cycle would always have zero true RUL.
- The [bootstrap](../src/assetpulse/evaluation/metrics.py) uses saved predictions,
  seed `2026` and 2,000 replicates. Each replicate draws 16 engines with
  replacement per fold, keeping each engine's cycles together across all
  models. Intervals are the 2.5th and 97.5th percentiles of the mean fold
  score or paired difference. An interval for a difference that includes
  zero means no detectable difference.

## All cycles and near-failure errors

The full histories contain 16,550 readings. The first 29 per engine have
state `INSUFFICIENT_DATA`. All three models produced 14,230 predictions
(85.98% coverage). Longer histories contribute more observations here.
The following diagnostics pool the 2,080 readings with 0 to 25 cycles left,
including failure. Positive bias means the model overestimates time left.

| Model | RMSE against true RUL, cycles | Bias against true RUL, cycles |
| --- | ---: | ---: |
| Constant | 68.70 | +68.29 |
| Cycle Only | 43.38 | +36.81 |
| Linear Regression | 16.61 | −1.25 |

## Local experiment record

The command prints the run ID and artifact directory. MLflow 3.18.2 uses
local SQLite (`mlflow.db`) and `mlruns/`. The parent run records the data,
split, protocol, Git revision, working tree status, source digest and feature
hashes. Each model has a child run. The local files stay outside Git.

| Artifact | Contents |
| --- | --- |
| `predictions.csv` | One row per engine and cycle, fold, state, both targets, predictions and sampling flag |
| `headlines.csv`, `paired.csv` | Mean fold errors and paired differences with intervals for both views |
| `diagnostics.csv` | Fold and pooled coverage, errors, R², bias, mean and median NASA penalty, true-RUL bands 0–25, 26–50, 51–100 and above 100 |
| `latency.csv` | Median and p95 time in microseconds for one prediction after warm-up, excluding features and I/O. Timings vary by machine. |
| `feature_hashes.json`, `test_like.md` | Input specification by fold and the table above |

## Limitations

The regressions can extrapolate. Of the 1,600 test-like sensor predictions,
59 were negative and 113 exceeded 125. Scoring keeps the raw outputs.
Negative predictions have no physical meaning and values above the cap
cannot establish how much extra life remains.

FD001 simulates one failure mode and one life per engine. It provides no
evidence about natural drift, outcomes after maintenance or financial return.
The intervals describe development engines with fixed predictions. The
small reserved sample may yield wide intervals in the final evaluation.
The [final evaluation ledger](../evaluations/ledger.json) remains unused.
M5 will compare caps, test cycle inclusion and rerun these references
alongside the other candidates before selecting a model family.
