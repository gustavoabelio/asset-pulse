# AssetPulse — Predictive Maintenance & Decision Intelligence Platform

## Product and users

Maintenance planners face two competing costs. A late intervention can leave
an engine running until failure. An early one discards usable cycles. AssetPulse
will let a planner compare these outcomes for a simulated fleet and let a model
developer trace each forecast back to the experiment that produced it.

V1 addresses three questions.

1. How many operating cycles remain before an engine may fail?
2. Given a forecast and the lead time to arrange work, when should a planner intervene?
3. Under what cost and lead-time assumptions does a predictive policy outperform
   the better of corrective and optimized preventive maintenance?

The study uses only **NASA C-MAPSS FD001**, a collection of simulated turbofan
degradation trajectories with operating settings and sensor readings. Replay
advances through stored observations. Costs are hypothetical. Conclusions apply
to the simulated conditions and cannot establish a financial return for an operator.

## Planned V1 workflow

| Area | User-visible outcome |
| --- | --- |
| Experiments | Reproduce data preparation, compare baselines and trained regressors on shared splits, inspect uncertainty and identify the selected model. |
| Model management | Trace dataset, code, feature definition and model version. Promote a compatible model, reload safely and roll back. |
| Telemetry replay | Start, pause, reset and adjust playback speed for multiple engines through failure. Inject duplicates, delays, missing cycles and invalid readings for testing. |
| Inference | Inspect each cycle's estimated remaining useful life (RUL), input quality, prediction state and exact model version. Retain history across model changes. |
| Maintenance decisions | Apply an explicit policy to eligible predictions, economic inputs and lead time. Keep the recommendation and its parameters separate from the forecast. |
| Economics | Compare corrective, preventive and predictive policies with an oracle reference. Inspect failures, planned work, potentially avoided failures, wasted life, cost per operated cycle, sensitivity and savings relative to the best alternative. |

The interactive simulator is for development data. The final evaluation runs
offline and produces immutable results that the application may display read-only.
The [protocol](protocol.md) specifies data access, scoring, selection and recovery.

## Planned interface

- **Fleet Overview** — engine condition, urgency and current recommendations.
- **Engine Details** — sensor history, RUL estimates over time, quality and model versions.
- **Maintenance Strategy Simulator** — cost assumptions, policies, sensitivity and the
  separately labelled final report.
- **Model Performance** — active version, metrics, experimental evidence and a link to MLflow.

The interface should be responsive and make degraded inputs and the difference
between interactive and final results easy to see.

## Architecture and technology

V1 is a local-first modular monolith. One FastAPI application will own the
operational modules. Offline jobs and online inference will import the same
`assetpulse.core` schemas and feature code. The model estimates RUL. A separate
decision module translates estimates into actions. Economic evaluation scores
policies against completed trajectories. The [six ADRs](adr/) record the boundaries.

| Scope | Technology |
| --- | --- |
| M0 tooling | Python 3.12, uv, Ruff, pytest and a GitHub Actions workflow |
| Planned data and ML | Pandas, NumPy, Jupyter for EDA, scikit-learn, XGBoost, MLflow Tracking and Model Registry |
| Planned backend | FastAPI, Pydantic, SQLAlchemy, Alembic and PostgreSQL |
| Planned interface | React, TypeScript, Recharts and Tailwind CSS |
| Planned local runtime | Docker and Docker Compose with local persistence |

The [roadmap](ROADMAP.md) distinguishes current work from planned capabilities.
V1 requires no cloud account, paid API or external inference service.

## Boundaries

- V1 excludes generative AI, LLMs, RAG, Langflow and n8n. Keep synchronous HTTP
  ingestion and the shared core. Microservices, queues, orchestration systems
  and feature stores are outside this design.
- V2 may explore PyTorch and LSTM, prediction intervals, FD002 and FD004,
  labelled drift experiments and champion/challenger monitoring. V2 stays local.
- V3 is the first cloud milestone. Its planned scope includes AWS S3, EC2,
  CloudWatch, IAM, Budgets and Terraform. No V1 or V2 feature may depend on them.
