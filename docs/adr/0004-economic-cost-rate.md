# ADR-004 — Economic evaluation by cost rate, with lead time and an oracle

**Status** — Proposed until the `protocol-v1-frozen` milestone.

## Context

Policies end a trajectory at different ages. Total cost per engine can reward
early replacement. A separate price for discarded life is arbitrary and would
count that loss twice.

## Decision

Compare cost per operated cycle using failure and planned replacement costs
(only the ratio matters) and lead time λ. The model forecasts, and the decision
engine applies costs. For each setting, tune policy parameters on development
engines and evaluate once on reserved engines via a frozen command-line job.
Limit the interactive simulator to development data. Use the better of the
two uniform oracle policies as the bound on achievable savings. Compare
predictive maintenance with the better of corrective and optimized preventive.

## Consequences

Two cost inputs and one lead time replace six inputs. Break-even analysis over
the cost ratio and lead time is central. Each engine contributes a single life
and all savings depend on hypothetical costs. See [protocol §8](../protocol.md#8-economic-evaluation).
