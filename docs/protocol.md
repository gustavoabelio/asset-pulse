# AssetPulse — Evaluation and operating protocol

## 1. Purpose and status

**Version** `protocol-v1` · **Scope** NASA C-MAPSS FD001 · **Status** Draft

This document defines the V1 evaluation and operating rules before model
development. Its source is Gustavo Abelio's *AssetPulse — Evaluation Protocol
and Initial ADRs (1).pdf*, 12 December 2026, pp. 1–21, SHA-256
`041461c8cbaba2069d090a2a06c46f853d78914bf32500f88146a502278670df`.
The section numbers match the source. Sections 12 and 14 link to the full
decisions and roadmap. Section 13 records how the final review affects the text.

The design constraints in §13 apply now. Proposed defaults may change through
the end of M2. Resolve the M1 and M2 evidence requirements, record the findings
and tag `protocol-v1-frozen` before declaring the protocol frozen. M5 outcomes
follow the predeclared rules. Changes outside those rules after freeze require
a new protocol version. Any change after a held-out evaluation creates
`protocol-v2` and leaves the previous results labelled `protocol-v1`. A version
change cannot restore the independence of used data.

## 2. Data and splits

Fetch raw files by script, verify their recorded checksums and keep them out
of Git. Keep the three populations disjoint. Identify the source partition
when interpreting engine IDs.

| Population | Engines | Permitted use | Influence on development |
| --- | ---: | --- | --- |
| Development | 80 complete | Cross-validation, tuning, model and threshold selection, interactive simulation | All development decisions |
| Reserved | 20 complete | One frozen final economic evaluation, then demonstration replay | None |
| Official test | 100 truncated | One official benchmark at the last observed cycle per engine | None |

### Assignment procedure

1. Make an engine table with one row for each of the 100 training engines.
   Store `engine_id`, lifetime $L$ and `bin`. Compute lifetime quartile edges
   over all 100 training engines. Apply only the balance fallback in §13.
2. Reserve 20 engines with a fixed-seed split stratified on `bin`.
3. Assign the 80 development engines to five folds using shuffled
   `StratifiedKFold` with a fixed seed on the engine table, stratified on `bin`.
4. Join both assignments to readings on `engine_id`. Never split individual
   readings. Reuse the same assignments for every model, seed and experiment.
5. Commit `splits/fd001_protocol-v1.json` mapping each training engine ID to
   `reserved` or its fold. Log the file's SHA-256 in every MLflow run.
6. Test counts, disjoint membership, exactly one assignment per engine,
   exactly one fold per development engine, every bin in every fold and the
   reserved set, and no engine whose readings span folds.

The split procedure needs training lifetimes. Access to those lifetimes for
stratification confers no permission to analyse reserved outcomes. The official
test supports only benchmarking because the observed trajectories end before
failure. Economics needs complete trajectories. See §13 for the narrow file
and length checks before freeze.

## 3. Target definition

Every metric, table and chart must identify the RUL quantity it uses.

| Quantity | Definition in operating cycles | Use |
| --- | --- | --- |
| True RUL | Remaining cycles to failure, computed below | Retrospective errors, economic ground truth and benchmark labels |
| Capped RUL | $\min(\text{true RUL}, \text{cap})$ | Training target and labelled metric variant |
| Predicted RUL | The model output in capped units | Decisions and display |

For **complete** training and reserved trajectories the last cycle $L$ is the
failure cycle. True RUL at observed cycle $t$ is $L-t$, including zero at $L$.

For **truncated** official trajectories the last observed cycle is $t_{\text{last}}$.
The official value $r$ is true RUL at that cycle. The implied failure cycle
is $F=t_{\text{last}}+r$ and earlier true RUL is $r+(t_{\text{last}}-t)$.
Only $r$ is an official label. Earlier values are derived. This right-censored
trajectory has no observed lifetime.

Keep the two conventions separate and test them in M1. Use only complete
trajectories for lifetime, economic simulation, retrospective evaluation and
test-like truncation. V1 never trains on official trajectories. Score just
their final observation against the official label and separately against
its capped variant.

### Cap selection

The default is 125 cycles. Compare caps $\{100,125,130,150\}$ using default
XGBoost hyperparameters on development folds. Measure test-like RMSE against
**true RUL** where true RUL is at most 100. Scoring each cap against its own
capped labels would change the reference between candidates. Keep 125 unless
a candidate beats it by more than one standard error across folds (§7).
Fix the cap before the comparative model runs. See §13 for the M4 reference runs.

A prediction at or above the cap gives no distance beyond it. Display “≥ cap”
and keep decision thresholds well below the cap.

## 4. Features and preprocessing

Use one function in `assetpulse.core` for training and serving. For a given
engine at cycle $t$, inputs can only come from cycles up to and including $t$.

- Use a trailing window of $W$ cycles. The proposed value is 30. Bound it by
  the shortest official trajectory as specified in §13 so benchmarking needs
  no padding. The estimate of about 31 cycles awaits verification.
- Compute the last value, mean, standard deviation, minimum, maximum, linear
  trend slope and last minus first value for each informative sensor.
- Run the M5 ablation with and without the cycle index. Age alone could
  otherwise dominate the model. Apply the paired rule in §13.
- Drop constant and near-constant columns by the training-only rule in §13.
  The estimate that roughly seven of 21 sensors will drop is provisional.
  Fit scaling on each training partition only. Refit selection and scaling
  on all development engines for the final fit.
- Encode the window, statistics, sensor order and feature column order in
  `FEATURE_SPEC_HASH`. Attach the training hash to every registered model (§10).

| Required test | Invariant |
| --- | --- |
| Prefix invariance | Features at $t$ from a prefix through $t$ equal those at $t$ from the full trajectory. This catches centred windows and global statistics. |
| Offline/online parity | Batch features equal the results of processing readings one at a time. |
| Fold isolation | Held-out fold values cannot change the fitted scaler or sensor selection. |
| Warm-up | Fewer than $W$ readings produces an explicit state and no RUL. |

## 5. Models and validation

Use identical assignments and evaluation points. Window models share the
feature specification. Both tuned families receive the same search budget.

| Model | Input or prediction | Role |
| --- | --- | --- |
| Constant baseline | Mean capped RUL of the training partition | Reference floor |
| Cycle-only baseline | Operating cycle index alone | Measure the signal attributable to age |
| Linear Regression | Window features | Interpretable candidate |
| Random Forest Regressor | Window features | Tree ensemble candidate |
| XGBoost Regressor | Window features | Gradient boosting candidate |

### Fold procedure

Within each outer training fold, give Random Forest and XGBoost 30 random
search trials each, with fixed search spaces and one fixed tuning seed. Use
one inner split holding out 20% of that training fold's **engines**, stratified
on `bin`. Score trials on that split. XGBoost uses the same inner split for
early stopping. Fix its tree count for the refit. Fit preprocessing within
each training partition. The outer validation engines take no part in tuning
or early stopping. Neither reference baseline nor Linear Regression is tuned.

Refit each fold's best configuration with three seeds for reporting. Use
the seed-averaged fold results in §7. The compute budget counts the stochastic
tree refits separately from the deterministic references.

### Evaluation views

1. **All cycles.** Cover every cycle of every validation engine. Long-lived
   engines contribute more observations. Retain warm-up states and report
   prediction coverage. A cycle without an estimate has no numeric residual (§9).
2. **Test-like.** For each validation engine uniformly sample $K=20$ truncation
   points from the inclusive range $[W,L-1]$ with a fixed seed. Share them
   across candidates. This view supports comparisons to benchmark numbers.
   The last training cycle always has true RUL zero and cannot stand in for
   a truncated test point.

For the **official benchmark**, predict once per engine from its last $W$
cycles. Use the official RUL file once for the frozen candidate under §7.

### Computational budget

| Step | Calculation | Fits |
| --- | --- | ---: |
| Cap, default XGBoost | 4 caps × 5 folds × 1 seed | 20 |
| Cycle ablation, default XGBoost | 2 variants × 5 folds × 1 seed | 10 |
| Stage A tuning | 2 families × 30 trials × 5 folds | 300 |
| Stage A refits | 2 families × 5 folds × 3 seeds | 30 |
| Stage B tuning for the selected tunable family | 30 trials × 5 inner folds | 150 |
| Stage B final fit | 1 model on all development engines | 1 |

The estimate is about 510 fits (511 in the listed full search) on roughly
20,000 window rows. Linear Regression skips Stage B tuning. Bootstrap,
economic grids and sensitivity sweeps reuse saved predictions without refitting.
There is no window or feature search beyond the specified ablation.

Aim for less than two hours on a laptop CPU. If an M5 timing test projects
more than three hours, reduce the budget to 20 trials for both families
**before the first real run**. Do not expand trial counts, seed counts or
search spaces in response to results.

## 6. Metrics and statistical reporting

Only the per-fold **test-like RMSE against capped RUL at the fixed cap**
decides model selection. For an observation $j$ and the labelled reference
$y_j$, define $e_j=\hat y_j-y_j$. Report both true and capped references
for MAE and RMSE, including the true-RUL variant for comparison with other work.

$$
\mathrm{MAE} = \frac{1}{n}\sum_{j=1}^n |e_j|,\qquad
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{j=1}^n e_j^2}.
$$

For bias and the NASA score use $d=\text{predicted RUL}-\text{true RUL}$.
Bias is the mean of $d$. Positive errors are optimistic and may cause late
intervention. The per-sample NASA penalty is asymmetric.

$$
s(d) =
\begin{cases}
e^{-d/13}-1 & d<0 \\
e^{d/10}-1 & d\geq 0
\end{cases}
$$

Report the **mean per sample** for comparison across different fold sizes.
Also report the median per-sample penalty because large errors dominate the
exponential score. Late predictions receive a larger penalty.

For each candidate also report $R^2$, bias, RMSE and bias by true-RUL band
(0–25, 25–50, 50–100, above 100), median and p95 inference latency and
out-of-fold economic cost. Highlight near-failure accuracy in the report.
These diagnostics do not affect the selection rule.

### Uncertainty

Give every headline number a 95% cluster bootstrap interval with $B=2000$.
Resample engines with replacement, retaining their observations together.
For comparisons, compute **paired differences** on the same engines and folds,
using the same resampled engines for both candidates. Call a difference
detectable only if its interval excludes zero. Otherwise write “no detectable
difference”. Overlap of two standalone intervals cannot decide this question.

## 7. Model selection and single-use held-out data

### One-standard-error rule

1. Only Linear Regression, Random Forest and XGBoost can be champion.
   The constant and cycle-only baselines remain references.
2. For each candidate $a$ average the three seed scores within each fold to
   get five values $x_{a,f}$ of test-like capped-RUL RMSE. Compute
   $m_a=\frac{1}{5}\sum_{f=1}^{5}x_{a,f}$.
3. Let $b$ have the lowest $m$. Its standard error is
   $SE_b=\operatorname{sd}_{\mathrm{sample}}(x_{b,1},\ldots,x_{b,5})/\sqrt{5}$.
4. Retain every family with $m_a\leq m_b+SE_b$.
5. Select the first retained family in this order — **Linear Regression,
   Random Forest, XGBoost**.
6. Publish the §6 diagnostics for all finalists. If the champion differs from
   $b$, name both and report the paired difference and its interval. The
   diagnostic results cannot change the choice.

### Single-use policy

Freeze the code commit, configuration, hyperparameters and cap before any
final look. Use immutable artifacts and log each final evaluation in MLflow
with `evaluation=final`, frozen candidate run ID and protocol version. Record
it in the ledger. A changed candidate gets no fresh independent look.

Before freeze, replay development engines only and label the dashboard
“development data, the model has seen these”. Reserved replay is for
demonstration after the frozen evaluation. Keep reserved and official labels
inaccessible to interactive features even then.

### 7.1 Final tuning and training

1. **Stage A.** Compare families by the fold procedure in §5. Discard those
   tuned configurations for final training.
2. **Selection.** Apply the one-standard-error rule to the Stage A results.
3. **Stage B.** For the chosen family alone, search the same space with
   30 trials, subject to the advance budget rule in §5. Score each trial by
   five-fold `StratifiedKFold` on the engine table for all 80 development
   engines, using the same primary metric. Choose the best trial. For
   XGBoost use the median early-stopping iteration across those inner folds
   as the tree count. Linear Regression skips this search.
4. **Final fit.** Refit sensor selection, scaling and the chosen model on all
   80 development engines with a fixed seed. End tuning here.
5. **Candidate freeze.** Commit and tag `candidate-v1-frozen`, register
   the model in MLflow with `candidate=frozen` and the §10 tags. Exclude all
   reserved engines from training. Git operations require authorization.
6. **Final evaluation.** Evaluate the reserved engines and official test once,
   record results in the ledger, point `champion` to the frozen version and
   publish the results regardless of outcome.

### 7.2 Exhausted data and later evaluations

Commit `evaluations/ledger.json` with the dataset, protocol version, candidate
run ID and date for every final evaluation. Refuse to evaluate a dataset
already in the ledger. Only explicit `--allow-exhausted` may override the
guard. Label **every** resulting output “exhausted set, not an unbiased
estimate”. This override never establishes fresh evidence.

After V1, the reserved FD001 engines may enter development for later work.
The official FD001 test is then a labelled reference only. Neither used set
can support superiority claims. Compare later FD001 models by repeated
grouped cross-validation over all development engines. State in the README
that those models have no held-out claim. Headline numbers must come from
unexhausted data or carry the exhaustion label.

For later unbiased comparisons such as LSTM or interval models, use untouched
data. Define and commit separate development, reserved and official-test
assignments for FD002 and FD004 before training on either subset.

## 8. Economic evaluation

Each complete trajectory contributes one life. Engine $i$ runs for $T_i$
cycles under the policy and ends in a failure costing $C_f$ or a planned
replacement costing $C_p$. Compare ratios of fleet totals.

$$
R=\frac{\sum_i c_i}{\sum_i T_i},\qquad c_i\in\{C_f,C_p\},\qquad
\rho=\frac{C_f}{C_p}.
$$

Normalizing $C_p=1$ leaves only the cost ratio $\rho$ to affect rankings
at a given lead time. Include interruption costs in $C_f$ and planned
downtime in $C_p$. Report wasted life separately without pricing it again.
These are assumed costs. Never claim measured financial return.

### Policies

Lifetime $L_i$ is known only retrospectively. The user sets lead time
$\lambda$ in cycles needed to organize maintenance. Never tune it.

| Strategy | End of the trajectory | Tuned inputs |
| --- | --- | --- |
| Corrective | Fail at $T_i=L_i$. | None |
| Preventive | Replace at $I$ if $I<L_i$, otherwise fail at $L_i$. | Interval $I$ |
| Predictive | Trigger at the first cycle $t$ completing $k$ consecutive estimates strictly below $\theta$. Replace at $t+\lambda$ only if $t+\lambda<L_i$, otherwise fail at $L_i$. Without a trigger, run to failure. | Threshold $\theta$ and persistence $k$ |
| Oracle | Use the better of the two uniform policies below. | None |

Include “never intervene” in both the $I$ and $(\theta,k)$ search grids.
It equals corrective maintenance, so optimized policies cannot have a higher
cost rate than corrective **on their development tuning sample**. No such
guarantee applies on reserved data. Low cost ratios may favour no intervention.

### Oracle bound

The oracle knows each $L_i$ in advance and needs no lead time. It can let an
engine fail or replace it at $L_i-1$. At the optimal rate $R^\ast$, planned
replacement is preferable exactly when $R^\ast<C_f-C_p$. This condition is the
same for all engines because the planned action always gives up one cycle.
For $N$ engines compute both rates and take the lower.

$$
R_{\text{oracle}}=\min\left(
\frac{N C_f}{\sum_i L_i},
\frac{N C_p}{\sum_i (L_i-1)}
\right).
$$

With $C_p=1$, failure gives a lower rate only for
$\rho<\sum_i L_i/\sum_i(L_i-1)$, a cutoff just above one. Compute both
rates even in this region.

### Evaluation procedure

1. Cache progressive predictions for every cycle from $W$ onward once per
   model version. Use out-of-fold predictions on development engines. Only
   the frozen final job may produce the reserved predictions with the final model.
2. For each $(\rho,\lambda)$, independently minimize development cost rate
   over $I$ and $(\theta,k)$ using comparable grid resolution. Disclose that
   preventive tunes one parameter and predictive tunes two. Fix the grids
   and tie-breakers in advance (§13).
3. **Interactive simulator.** For user settings, tune and evaluate on
   development engines using out-of-fold predictions. Label manual $\theta$
   or $I$ as “manual”. No API route may access reserved or official labels.
4. **Frozen final job.** Use a command-line job once under §§7.1–7.2.
   Tune on development engines for each predeclared setting and apply the
   resulting policies once to reserved engines. Log immutable results with
   `evaluation=final` in MLflow and update the ledger. The headline setting
   is $(\rho,\lambda)=(10,10)$.
5. Display those stored results read-only with protocol and model versions
   and engine-level intervals (§6). Changing dashboard inputs must never
   trigger reserved evaluation.

### Outputs and sensitivity

Report failures, planned replacements, failures avoided, wasted life
$\sum_{i\text{ replaced}}(L_i-T_i)$ and cost rate by strategy.
Take $R_{\text{alt}}=\min(R_{\text{corrective}},R_{\text{optimized preventive}})$.
The headline saving compares predictive maintenance with that better alternative.
The second measure is the fraction of the oracle's possible gain captured.

$$
\text{saving}=\frac{R_{\text{alt}}-R_{\text{pred}}}{R_{\text{alt}}},
\qquad
\text{captured share}=\frac{R_{\text{alt}}-R_{\text{pred}}}
{R_{\text{alt}}-R_{\text{oracle}}}.
$$

The main product result is the full sensitivity grid
$\rho\in\{1.2,2,5,10,20,50\}$ and $\lambda\in\{0,5,10,20\}$.
Re-optimize at every point. Evaluate all 24 settings once in the frozen job,
including the break-even $\rho$ for each $\lambda$ below which predictive
stops beating preventive. The interactive grid uses development data.
Report the full range of outcomes even when predictive loses.

Also evaluate all development out-of-fold predictions with policy parameters
tuned on the other folds. Label this complementary analysis as lower variance
but dependent on model selection.

### Boundary cases

| Condition | Required behaviour |
| --- | --- |
| $C_f\leq0$ or $C_p\leq0$ | Reject the input. |
| $\rho<1$ | Accept it. Corrective is optimal by construction. Both tuned strategies select “never intervene” and the dashboard explains why. |
| $I<1$, $k<1$, $\theta\leq0$ or $\lambda<0$ | Reject the input. |
| Empty fleet or $\sum_i T_i=0$ | Return an error without a rate. |
| $L_i<2$ | Reject during data validation so the oracle has at least one operated cycle. |
| Oracle and alternative rates equal or relative difference below $10^{-9}$ | Display the captured share as “not defined”. |
| Bootstrap | Draw $N$ engines with replacement from $N\geq1$. Exclude and count undefined shares. Suppress the share interval if more than 5% of resamples are undefined. |

## 9. Ingestion and inference semantics

Ingest readings synchronously over HTTP. The reading key is
`(run_id, engine_id, cycle)`. Commit the reading before inference. Keep
predictions append-only. No queue is involved.

| Situation | Behaviour |
| --- | --- |
| Exact duplicate | Count it. Return the same successful response without repeating completed work. Complete any interrupted inference as described below. |
| Same key, different payload | Log and reject with HTTP 409. Keep the stored reading unchanged. |
| Older cycle | Store it and predict using its own history through that cycle. Preserve later predictions and prevent this result from replacing a newer operational recommendation. |
| Up to two missing cycles inside a ready window | Carry the last value forward and mark the prediction `DEGRADED`. |
| More than two missing cycles | Return `INSUFFICIENT_DATA` without RUL. |
| Fewer than $W$ readings so far | Warm-up takes precedence. Return `INSUFFICIENT_DATA` without RUL. |
| Invalid schema | Log and reject with HTTP 422. |
| Value outside the development range plus margin | Persist with a quality flag and treat that value as missing in the window (§13). |
| Deterministic model failure | Preserve the reading. Append `ERROR` with an error code, final for that model version. |
| Transient database or model loading failure during inference | Roll back inference. Leave no prediction and retry by recovery. |
| Engine already marked failed | Reject a new reading with HTTP 409. |

### Prediction, decision and failure records

Use states `OK`, `DEGRADED`, `INSUFFICIENT_DATA` and `ERROR`. Only `OK` may
drive actions in the dashboard or decision engine. Show `DEGRADED` clearly
as lower confidence. Store run, engine, cycle, model name and exact version,
`FEATURE_SPEC_HASH`, predicted RUL in capped units when available, state,
window completeness and computation time. An explicit replay with a different
version adds records. A reload cannot rewrite history.

The decision module reads predictions and the cost configuration. It writes
recommendations with policy parameters to its own table, keeping the latest
operational recommendation monotonic in cycle for each run and engine.
The model has no cost inputs and the decision module needs no model internals.

True RUL is unknown during operation. At trajectory end the simulator sends
`engine_failed` with the failure cycle. Close the engine and compute each prior
prediction's retrospective error against true RUL. Store these results per
prediction and model version without changing the original prediction.

### Idempotent completion and concurrency

A reading is **unprocessed** exactly when it has no prediction row under
**any** model version. Derive this condition instead of storing a status flag.

1. **Transaction A.** Insert the reading and ensure an `engine_state` row
   for `(run_id, engine_id)` using `ON CONFLICT DO NOTHING` for both. Compare
   stored and incoming payloads on duplicate keys. Commit before inference.
2. **Transaction B.** Hold the model reference from transaction start. Acquire
   the engine row with `SELECT … FOR UPDATE`. **After locking**, recheck for
   an existing prediction across all versions, even if `champion` changed
   while waiting. For normal completion, return the existing prediction if
   found. Otherwise build the window from committed readings through this
   cycle, predict and insert with
   `ON CONFLICT (run_id, engine_id, cycle, model_version) DO NOTHING`. Commit.
   Explicit versioned replay is a separate operation from completion.

A crash between A and B leaves a committed unprocessed reading. A client
retry follows the duplicate path into B if completion is still needed.
At startup and every 30 seconds (proposed), a sweep takes unprocessed readings
older than 30 seconds with `FOR UPDATE SKIP LOCKED`. Apply B in
`(run_id, engine_id, cycle)` order. Retry and sweep share the lock and recheck.
The versioned unique key alone cannot prevent a second completion across
a model swap.

Different engines can proceed in parallel. Serialize requests for each
engine. A model swap is atomic. In-flight requests finish with the reference
they acquired and record that exact version. Transient failures leave work
for recovery. A deterministic error row counts as completed work.

### Required integration tests

Use real PostgreSQL in CI once ingestion is implemented.

| Scenario | Expected result |
| --- | --- |
| Kill the process between A and B, then restart | One reading and one prediction after recovery |
| Two identical requests concurrently | One reading, one prediction, two successful responses |
| Concurrent cycles of one engine | Both predicted using only their respective histories |
| Retry races the sweep, including across a model swap | Exactly one completion after the locked recheck |
| Reload during inference | Every prediction identifies the version that produced it |
| Delayed cycle after a newer recommendation | Later predictions and the latest operational recommendation remain intact |

## 10. Model registry and serving compatibility

Serve the concrete version behind the MLflow registry alias `champion`.
Use aliases instead of stages. Pin MLflow and its client to exact versions
when introduced. Log parameters, metrics and artifacts. Attach these tags
to every training run and registered model.

| Tag or identity | Meaning |
| --- | --- |
| `git_sha` | Code commit |
| `dataset_sha256` | Raw dataset identity |
| `split_version` and the split file's SHA-256 | Engine assignments |
| `feature_spec_hash` | Compatibility with serving code |
| `rul_cap` and `window` | Target and feature settings |
| `protocol_version` | Evaluation rules |

### Load and reload

1. Resolve `champion` to a concrete version.
2. Load it and compare `feature_spec_hash` with the running code's
   `FEATURE_SPEC_HASH`. Abort on mismatch.
3. Run a warm-up prediction on a stored fixture window. Require a finite,
   in-range result.
4. Swap the active reference atomically. New requests use the new version.
   Requests already in flight keep their original version (§9).
5. If any of steps 1–3 fail, retain the current model, log the reason and
   return a reload error.

Protect reload with an admin key from the environment. To roll back, move
the alias back and reload. Promotion requires the §7 selection rule and a
tag on the promoted version linking to the supporting run.

V1 uses a dedicated MLflow database on the same PostgreSQL instance as the
application and a local artifact volume. Retrospective per-version metrics
belong in the application database. Link the dashboard to the MLflow UI.
In V3, configure S3 as the artifact root and retrain models in the cloud
environment instead of migrating models.

## 11. Known limitations and honest claims

Give the README and the model card their own plain-language limitations section.

- **Simulation.** C-MAPSS simulates degradation. Replay reads stored files.
  There is no live telemetry from physical equipment.
- **Favourable construction.** FD001 has a single failure mode, clean sensors
  and widely varying lifetimes. A fixed preventive interval must be short
  to avoid failures. This can favour predictive maintenance by construction.
  Explain how the margin changes with model error, lead time and cost ratio.
- **One life per engine.** The first replacement or failure ends simulation.
  There are no observations after an intervention.
- **Costs.** The assumed ratio determines cost rankings at fixed lead time.
  The simulation cannot establish real financial return.
- **Precision.** About 20 reserved engines can yield wide intervals. Show them.
- **Drift and feedback.** There is no natural drift. Label any injected drift.
  True RUL arrives late and accuracy becomes known retrospectively.
- **Scale.** The planned workload is tens of thousands of readings. A
  scalability claim requires measurements.

Only describe implemented and verified capabilities. A report may document
leakage controls and intervals, measured cost-rate savings with a confidence
interval against the best alternative under stated assumptions, model-version
traceability, and tested tolerance of duplicates, delays and gaps. Use the
paired criterion in §6 for superiority. Do not claim real savings or deep
learning results before supporting evidence exists.

## 12. Initial ADRs

The six decisions govern the design. Each record has status **Proposed**
until the protocol freeze, when the records become **Accepted**.

- [ADR-001 — Local-first modular monolith with a shared core package](adr/0001-local-first-modular-monolith.md)
- [ADR-002 — Capped RUL as training target, three labelled RUL definitions](adr/0002-capped-rul.md)
- [ADR-003 — Engine-grouped validation and single-use held-out data](adr/0003-engine-grouped-validation.md)
- [ADR-004 — Economic evaluation by cost rate, with lead time and an oracle](adr/0004-economic-cost-rate.md)
- [ADR-005 — MLflow registry aliases with a feature-specification compatibility check](adr/0005-mlflow-registry-aliases.md)
- [ADR-006 — Synchronous idempotent ingestion, no message queue](adr/0006-synchronous-idempotent-ingestion.md)

## 13. Freeze status

### Fixed by this version

| Sections | Binding choices |
| --- | --- |
| 1–3 | FD001, 80/20 training split, lifetime bins and five stratified engine folds, three RUL quantities and separate trajectory conventions |
| 4–5 | Trailing statistics on informative sensors, specification hash, five models, 30-trial budget with the advance timing rule, one Stage A inner split, three refit seeds |
| 6–7 | Test-like capped RMSE, one-standard-error rule and family order, Stage B on all 80 development engines, candidate freeze, single look, ledger and exhaustion |
| 8 | Fleet cost rate, two-policy oracle, fixed 24-point sensitivity grid and headline (10, 10), independent frozen job and development-only interaction |
| 9–10 | Reading keys, prediction states, recovery and concurrency, alias, compatibility check and safe reload |
| 12 | ADR-001 through ADR-006 accepted at protocol freeze |

### Decisions resolved by evidence

No row below has an observed result in M0. Write M1 and M2 findings to
`docs/eda_findings.md`. Apply the two M5 rules without discretion and report
their outcomes in the experiment report.

| When | Question | Predeclared rule |
| --- | --- | --- |
| M1 | Do the RUL conventions match the files? | Confirm zero at the final complete cycle and the official label at the last observed test cycle. Test both. If a convention differs, adjust only the §3 formulas and document the correction. |
| M1 | Are there missing values, duplicate rows or engines with fewer than two cycles? | Expect none. Reject violations and record findings. |
| M2 | How long is the shortest official test trajectory? | Set $W=\min(30,\text{shortest official length})$. |
| M2 | Which sensors and operating settings vary usefully? | Drop a column if it has at most two distinct values or its standard deviation is below $10^{-3}$ times the absolute mean. Compute on each fold's training part. Report the list in EDA and record it in the feature specification. |
| M2 | Are lifetime bins balanced? | Use quartiles from all 100 training engines. If any bin has fewer than three engines in any fold, use terciles. |
| M2 | How wide should plausible sensor ranges be? | Extend each development training minimum and maximum by 10% of their span on each side. Measure flags on **different development engines**. If more than 0.1% of development readings are flagged out of fold, widen to 20%. |
| M5 | Which cap should be used? | Apply §3 to true RUL at most 100, with 125 as the default. |
| M5 | Does the cycle index help? | Keep it only for an improvement in test-like RMSE whose paired bootstrap interval excludes zero. Remove it otherwise. |

### Reference discrepancies and final review

The following interpretations preserve the evaluation boundaries and make
the review instructions explicit. No empirical result is assumed.

- **Split and isolation (§§2–4).** The source initially calls 80/20 proposed
  and later fixes it. Follow its freeze table. M1 records the assignment.
  If the M2 bin fallback fires, regenerate and retest it before freeze and
  record the changed hash. Before final evaluation limit held-out access to
  required integrity, assignment, convention and length checks. Use file
  structure, documented label semantics and synthetic examples for convention
  tests. Do not inspect held-out outcomes, label distributions or model scores.
- **Warm-up (§§5, 9).** The all-cycle view covers the trajectory, while §9
  forbids warm-up estimates. Account for missing predictions explicitly
  and compute numerical errors only where a prediction exists.
- **Experiment order (§§3, 5, 14).** M4 runs the harness with provisional
  settings. Treat those results as references. Recompute comparable results
  with the M5 cap and feature choice before selecting a family.
- **Intervals (§§6, 11).** The source's claims table mentions overlap of
  individual intervals. The paired-difference rule in §6 and the final
  review govern all comparisons.
- **Policy parameters (§8).** The sensitivity settings are fixed. The
  numerical grids for $I$, $\theta$ and $k$ and all policy tie-breakers
  are absent. Record and fix them before any policy evaluation. Do not
  adjust them after observing performance.
- **Quality and concurrency (§§9–10).** Validate ranges out of fold to
  avoid testing extrema on their fitting engines. Recheck prediction existence
  after locking across versions. Keep delayed recommendations from superseding
  newer ones. Interpret version changes by transaction start, including
  requests that finish after a swap.
- **Sequence (§14).** The requested initial lint and test workflow belongs
  to M0. Extend CI after M6 for operational services. Section 6 requires
  out-of-fold cost in the M5 comparison report. Implement the offline
  evaluator for those diagnostics and verify the final job before M6's
  single look. The interactive simulator remains later work.

### Values still to specify before use

The source requires fixed seeds and search spaces without supplying their
numeric values. Record the split seed before splitting and the sampling,
tuning, refit and bootstrap seeds and search spaces before their respective
runs. The given error bands share endpoints. Document non-overlapping
boundary conventions before scoring. The source does not specify how to
choose among multiple qualifying caps or how to report a break-even crossing
between grid points. Settle these details before the relevant comparison
and record any protocol change under §1. Never infer a rule from results.

## 14. Implementation roadmap

The [roadmap](ROADMAP.md) preserves the milestone sequence, effort estimates,
deliverables, tests and gates. Review each completed milestone and obtain
authorization before starting the next one.
