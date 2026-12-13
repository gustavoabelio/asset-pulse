# ADR-002 — Capped RUL as training target, three labelled RUL definitions

**Status** — Proposed until the `protocol-v1-frozen` milestone.

## Context

Early degradation is hard to observe. Training on an exact countdown during
that period can teach the model noise.

## Decision

Train on `min(true RUL, cap)`. Start with 125 cycles and choose the cap by
development cross-validation under [protocol §3](../protocol.md#3-target-definition).
Name true, capped and predicted RUL separately in every result. Decisions use
predicted RUL. True RUL serves only as ground truth in decision evaluation and
economic simulation.

## Consequences

An estimate at or above the cap gives no distance beyond it. Display “≥ cap”
and keep thresholds well below it. Report errors against both label variants
because different caps and label conventions limit comparisons across studies.
