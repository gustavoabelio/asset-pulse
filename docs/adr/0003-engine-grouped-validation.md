# ADR-003 — Engine-grouped validation and single-use held-out data

**Status** — Proposed until the `protocol-v1-frozen` milestone.

## Context

Only 100 complete training engines are available. Splitting readings from the
same engine across folds or repeatedly inspecting held-out outcomes biases
performance estimates.

## Decision

Stratify a table of engines by lifetime, separate development and reserved
engines, assign five stratified development folds and join assignments to
readings. Select a family on development data with the one-standard-error
rule. Give the frozen candidate one final evaluation on reserved and official
test data. Record it in MLflow and the evaluation ledger.

## Consequences

Training uses fewer engines. About 20 engines support the final economic
comparison, so publish the potentially wide intervals. An evaluated set is
exhausted. Versioning the protocol cannot restore its independence. Apply
[protocol §7.2](../protocol.md#72-exhausted-data-and-later-evaluations) to later work.
