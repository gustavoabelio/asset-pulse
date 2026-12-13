# ADR-001 — Local-first modular monolith with a shared core package

**Status** — Proposed until the `protocol-v1-frozen` milestone.

## Context

Training and inference need identical features. The expected load is about
100 engines with one reading per engine per cycle.

## Decision

Run one FastAPI application locally with Docker Compose. Give ingestion,
inference, decisions, economics and registry access their own modules.
Both training and serving import feature preparation and data schemas from
`assetpulse.core`. Keep the decision engine separate from the predictive model.

## Consequences

There is one deployable application and one definition of each feature.
Package boundaries and tests must control the tighter coupling. Introduce
microservices, queues or orchestrators only if a measured problem warrants
revisiting this decision.
