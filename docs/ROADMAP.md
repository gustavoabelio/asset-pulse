# Implementation roadmap

**Current scope** — M0 only. Each milestone depends on completion and review
of the previous one. Report the evidence, stop and obtain authorization before
starting the next milestone. A planned commit or tag requires separate Git
authorization. The [protocol](protocol.md) defines the methods and §13 records
the sequence adjustments from the final review.

## M0 — Repository and tooling · 2–4 h

**Deliver.** An installable `src/assetpulse` package with `core`, a smoke test,
a pinned interpreter and locked development environment, Ruff and pytest
configuration, a lint and test workflow, README, project specification,
protocol, six ADRs and development instructions.

**Gate.** A clean locked sync installs the package. Lint, format check and
pytest pass locally. Review the documentation against the reference and check
that no later milestone functionality or dependencies have been introduced.
A configured workflow is sufficient here. Report remote runs separately.

## M1 — Dataset · 5–8 h

**Deliver.** Fetch FD001 with checksum verification. Load and validate the
schema, build the engine table and split manifest, implement the two true-RUL
conventions and record the M1 findings from §13. Fix the split seed before use.

**Gate.** Test checksum failures, bad schemas, missing values, duplicates,
short trajectories, membership counts, bin coverage, disjoint folds and RUL
boundaries for complete and truncated examples. Check the assignment hash
and commit `splits/fd001_protocol-v1.json`. Keep raw files outside Git and
enforce the restricted access in §§2–3.

## M2 — Exploratory data analysis · 8–12 h

**Deliver.** A notebook studying development sensor variation, distributions
and degradation trajectories. Record all M1 and M2 findings in
`docs/eda_findings.md`. Resolve window length, informative columns, lifetime
bins and plausible ranges under §13. For the official length constraint use
only the required structural metadata.

**Gate.** Reproduce the findings, test the bin fallback and rerun split checks
if it applies. Verify that plausible ranges are evaluated on engines excluded
from their fit. Resolve all M1/M2 rows, accept the six ADRs at freeze and
tag `protocol-v1-frozen`. The cap and cycle ablation remain M5 experiments.

## M3 — Feature library · 8–12 h

**Deliver.** A single causal feature function in `assetpulse.core` and a
versioned specification with `FEATURE_SPEC_HASH`.

**Gate.** All four §4 tests pass — prefix invariance, offline/online parity,
fold isolation and warm-up. Verify that the hash reflects the feature order
and settings used for training.

## M4 — Evaluation harness and baselines · 10–14 h

**Deliver.** Both evaluation views, test-like sampler, metrics, engine
bootstrap on saved predictions, ledger guard and local MLflow tracking.
Run the constant and cycle-only baselines and Linear Regression with
documented provisional settings. Keep held-out data inaccessible.

**Gate.** Test metric examples and NASA asymmetry, truncation endpoints,
deterministic sampling, paired engine resampling and the exhausted-set guard.
One documented command reproduces the baseline table from development data.
This is the first publishable results milestone. Include protocol, baseline
evidence and limitations in the README.

## M5 — Model comparison · 8–12 h

**Deliver.** Record the fixed search spaces and seeds. Run the timing check
before the real search, select the cap and test cycle inclusion. Compare the
references and all candidates on the final settings. Run Stage A with the
same budget for Random Forest and XGBoost. Save out-of-fold predictions.
Report paired intervals and the reason for the selected family.

**Offline economic diagnostics.** Section 6 requires out-of-fold cost for
each candidate. Fix the numerical policy grids and tie-breakers before
evaluating policies. Implement the offline calculations in §8 and test them
on synthetic examples and saved development predictions for this report.
Keep these diagnostics outside model selection. The original effort figures
do not budget this work separately.

**Gate.** Test the budget rule, outer-fold isolation, paired ablation, seed
aggregation and one-standard-error selection, including a case where the
simpler finalist wins. Reproduce the chosen family from saved results alone.
No reserved or official score may influence this decision.

## M6 — Final training and single look · 5–8 h

**Before the final look.** Reuse the tested offline evaluator from the M5
diagnostics. Validate the complete command-line job, including the ledger
guard, without accessing reserved outcomes.

**Deliver.** Run Stage B for the selected family when applicable, refit on
all development engines, freeze the candidate with `candidate-v1-frozen`
and register it with MLflow. Run the frozen economic grid on the reserved
engines and the benchmark on the official test once. Update the ledger,
set `champion` and write the first model card.

**Gate.** Before final access, test the rate as a ratio of sums, strict
replacement boundaries, lead time, no intervention, both oracle branches,
invalid inputs, undefined shares, all 24 settings and ledger refusal on
reuse. Verify preprocessing provenance and candidate tags. Publish immutable
results with intervals, limitations, model identity and ledger entry regardless
of which strategy wins.

## Remaining V1 work · 65–90 h

After M6, implement the operational parts of §§8–10. The source leaves their
individual milestones open. Define and review each gate before starting it.

| Area | Evidence required |
| --- | --- |
| FastAPI, PostgreSQL and inference | Schema and migration checks, real PostgreSQL recovery and concurrency tests in CI, version attribution, compatibility, safe reload and rollback |
| Telemetry replay | Reproducible multi-engine playback, speed and lifecycle controls, failure events and injected duplicates, gaps, delays and invalid inputs |
| Decisions and interactive economics | Only eligible predictions drive actions, late results preserve newer recommendations, development-only simulation and read-only final reports |
| Dashboard, Compose, extended CI and documentation | Verify the four planned views, local startup, end-to-end replay and documented limitations |

## Estimates

The reference estimates 46–70 hours through M6 and roughly 110–160 hours
for the full V1 MVP, around six to eight weeks at 20 hours per week with a
±30% margin. These are single-developer estimates. Later V2 and V3 scope is
outlined in the [project specification](PROJECT_SPEC.md).
