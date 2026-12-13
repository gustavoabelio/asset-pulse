# ADR-006 — Synchronous idempotent ingestion, no message queue

**Status** — Proposed until the `protocol-v1-frozen` milestone.

## Context

With about 100 engines sending one reading per cycle, the material risks are
duplicates, gaps and out-of-order delivery. Throughput has yet to justify a queue.

## Decision

Ingest over synchronous HTTP. Enforce uniqueness on `(run_id, engine_id, cycle)`
and detect payload conflicts. Commit readings before inference and append
predictions with explicit states for degraded inputs. Derive unprocessed
status from missing predictions. Serialize completion with a per-engine row
lock and recover interrupted work with a periodic sweep.

## Consequences

Operation stays simple and failure paths are directly testable. Reconsider a
queue only for a measured need such as sustained ingestion latency or consumers
requiring decoupling. See [protocol §9](../protocol.md#9-ingestion-and-inference-semantics).
