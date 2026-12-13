# ADR-005 — MLflow registry aliases with a feature-specification compatibility check

**Status** — Proposed until the `protocol-v1-frozen` milestone.

## Context

A model can load successfully after a feature change yet produce invalid
forecasts if the serving code constructs inputs differently.

## Decision

Serve the concrete version resolved from `champion`. Compare the registered
`feature_spec_hash` with the running code before loading it into service.
Require an admin key for reload and keep the previous model active on any
failure. Record the exact model version for every prediction.

## Consequences

The compatibility check exposes mismatches between training and serving.
Rollback moves the alias back and reloads the model. A change to feature
code requires retraining and a new registered version. The reload sequence
is in [protocol §10](../protocol.md#10-model-registry-and-serving-compatibility).
