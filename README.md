# AssetPulse

AssetPulse is a predictive maintenance project for simulated turbofan engines.
The first study will use NASA C-MAPSS FD001 to estimate remaining useful life
(RUL) in operating cycles and compare the cost per cycle of different maintenance
policies. The question is when a forecast is useful enough to justify acting on it.

**Current scope — M0.** The repository contains an installable Python package,
development tools, a smoke test and the evaluation plan. There are no trained
models, results or running services yet.

## Local setup

Run these commands from the repository root on Linux or in the WSL2 Linux
filesystem. The project pins CPython 3.12.16 in `.python-version` and uses
`uv` 0.13.15 for the interpreter, virtual environment and dependency lock.
The first sync needs network access. No dataset, Docker daemon or credentials
are required for M0.

If this checkout has no `.tools/bin/uv` and `uv` is unavailable on your PATH,
install it locally once with the versioned installer.

```bash
mkdir -p .tools/bin
curl -LsSf https://astral.sh/uv/0.13.15/install.sh -o .tools/install-uv.sh
UV_UNMANAGED_INSTALL="$PWD/.tools/bin" sh .tools/install-uv.sh
```

In each new Bash session, load the optional local paths and sync from `uv.lock`.
The settings keep the interpreter and cache under `.tools/` and the environment
in `.venv/`.

```bash
source .env.example
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

The test checks that the installed distribution exposes `assetpulse.core`.
[GitHub Actions](.github/workflows/ci.yml) is configured to run the same checks
on pushes and pull requests.

## Study limitations

- FD001 contains simulated degradation. Future telemetry replay will read stored
  trajectories. It cannot measure the behaviour of a live fleet.
- One failure mode, clean sensors and a wide lifetime spread can favour predictive
  maintenance over a fixed interval. The comparison will vary lead time and the
  assumed failure-to-replacement cost ratio. It cannot establish real savings.
- A trajectory ends at the first intervention or failure. There is no evidence
  about subsequent service life. A reserved set of 20 engines may give wide intervals.
- True RUL becomes known retrospectively. The dataset has no natural drift, so
  any injected drift must be identified. The intended workload is tens of
  thousands of readings. Scalability has yet to be measured.

## Project documents

- [Product scope and planned stack](docs/PROJECT_SPEC.md)
- [Evaluation and operating protocol](docs/protocol.md)
- [Architecture decisions](docs/adr/)
- [Milestones and acceptance criteria](docs/ROADMAP.md)
