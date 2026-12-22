# Live win probability: overview

**Question:** after each lap of a race, what is each driver's chance of winning?

**Status (22 December 2026):** the code is finished, and 12 tests pass on generated races, on both GPU and CPU. The real download and training have **not been run yet**.

**Code:** [win-probability/](../../win-probability/)

## The pipeline

```
TracingInsights (GitHub)
   │  data.py       race laps + qualifying, 2022-26, winner marked  →  data/race_laps.parquet
   ▼
features.py   19 numbers per driver per lap; arrays of (races, laps, 22 driver slots, features)
baseline.py   position-only chances; LightGBM on single laps
model.py      GRU per driver + softmax across the field
   ▼
train.py      train, choose by validation log loss, score tests
              →  results/scores.json, gru.pt, calibration.html, replay.html
tests/        12 checks on generated races: uv run pytest
```

## How to run it

```bash
cd win-probability
uv run python data.py
uv run python train.py --replay "2025 Dutch Grand Prix"
```

## The other docs

- [build-log.md](build-log.md): how it was built.
- [how-it-works.md](how-it-works.md): plain English.
- [debugging.md](debugging.md): what to check, especially on the first real run.
- [extending.md](extending.md): next steps.
