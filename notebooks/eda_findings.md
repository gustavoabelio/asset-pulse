# FD001 findings · M1 and M2

[Executed notebook](01_fd001_eda.ipynb) · [Protocol checks](../src/assetpulse/data/eda.py) ·
[Engine assignments](../splits/fd001_protocol-v1.json)

At cycle 150, engines 1 and 2 had **42 and 137 cycles left** respectively.
Across the 80 development engines, lifetimes ranged from 128 to 362 cycles
with a median of 197.5. A cycle-only baseline will give the same forecast
to engines of the same age. The later comparison will measure what the
sensor histories add.

## M1 · Data integrity and target conventions

The NASA C-MAPSS FD001 files describe simulated trajectories. The original
[archive and file hashes](../src/assetpulse/data/source.py) identify the input.
The 100 complete training histories contain 20,631 readings. The five
development folds contain **16,550 readings** in total. The other 20 engines
remain reserved. The 100 official test trajectories end before failure.
Their engine IDs are local to the test file.

- The M1 checks found no missing or non-finite values, duplicate engine-cycle
  keys, cycle gaps or histories shorter than two cycles. Each reading has
  26 fields. The official label file has one integer per test engine.
- On a complete history, true RUL at cycle `t` is `L - t`. On all 80
  development engines it decreases by one each cycle and ends at zero.
- On a truncated history, the official label `r` belongs to the last
  observed cycle. Earlier RUL values would be `r + (t_last - t)`.
  [Synthetic tests](../tests/test_cmapss.py) check that convention without
  scoring the official data. M2 never opens the official label file.

## M2 · Decisions under protocol v1

### Keep the split and use a 30-cycle window

The window rule gives `min(30, 31) = 30` using only the shortest official
observation count. At cycle 150 this would cover cycles 121 through 150.
The check reads only the engine and cycle fields of the verified test file.

The original quartile boundaries use all 100 training lifetimes solely for
stratification. Each row below describes the 16 development engines held
out in one round. The minimum cell has **three engines**. The rule calls
for terciles only below three, so the M1 assignments stay unchanged.

| Fold | Q1 | Q2 | Q3 | Q4 | Readings checked | Flagged |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | 5 | 3 | 4 | 3,394 | 0 |
| 1 | 4 | 5 | 3 | 4 | 3,219 | 0 |
| 2 | 4 | 4 | 4 | 4 | 3,404 | 0 |
| 3 | 4 | 4 | 4 | 4 | 3,214 | 0 |
| 4 | 4 | 4 | 4 | 4 | 3,319 | 0 |

Split seed `42` · SHA-256 `b989b40d2cdada2e1a0717c8f1a616db698cac51ba882a260988c3f0272284b5`

### Apply the same variation rule within every training partition

Each round used 64 engines to count distinct values and compute the
population standard deviation (`ddof=0`) and absolute mean. All five rounds
gave the same decisions.

| Observation | Sensors | Operating settings |
| --- | --- | --- |
| Constant | 1, 5, 10, 16, 18, 19 | 3 |
| Exactly two distinct values | 6 | None |
| More than two values, standard deviation below 0.001 × absolute mean | 2, 8, 13 | None |
| Pass both checks | 3, 4, 7, 9, 11, 12, 14, 15, 17, 20, 21 | 1, 2 |

The protocol estimated seven sensor exclusions. The relative spread
criterion removes three more, leaving eleven. Sensor 2 illustrates the
trade-off. Its median rose from the first to the last 30 cycles on all 80
engines, yet its training standard deviation ranged from 0.493 to 0.504
against a cutoff near 0.643. The rule stands. These observations cannot
establish predictive value. Future fits must repeat selection on their own
training rows. Passing the screen alone does not add settings to the model.

### Keep the 10% sensor margin

For each of the 21 sensors, extend the training minimum and maximum by
10% of the training span on each side. Check the other 16 engines and
count a reading once if any sensor exceeds its limits. Across all folds,
**0 of 16,550 readings** were flagged. The protocol widens the margin to
20% only above a pooled rate of 0.1%. This checks ordinary simulated
readings. Detection of corrupted inputs remains untested by this analysis.

## Reproduce

Run from the repository root in Bash. The FD001 command reuses verified
local files and downloads missing ones. Run it once for a fresh checkout.

```bash
source .env.example
uv sync --locked --group eda
uv run --locked --group eda python -m assetpulse.data.fd001
uv run --locked --group eda jupyter execute notebooks/01_fd001_eda.ipynb
```

To explore interactively, select `.venv/bin/python` as the notebook kernel
in VS Code. The saved notebook includes the plots. Add `--inplace` to the
execution command to refresh the saved outputs.

The analysis resolves the M1 and M2 data questions. Protocol v1 and its six
ADRs were accepted at the freeze on commit `f204b2a` (local tag `protocol-v1-frozen`).
Cap selection and the cycle-index ablation belong to M5. No model was
trained or scored here.
