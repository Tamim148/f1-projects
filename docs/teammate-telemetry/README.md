# Teammates from telemetry: overview

**Question:** can a neural network tell two teammates apart from their speed, throttle, brake, gear and RPM alone? Because the car is the same, what it learns should be driving style.

**Status (20 December 2026):** the code is finished, and 11 tests pass on generated laps. The real download and training have **not been run yet**. Run them next, as below.

**Code:** [teammate-telemetry/](../../teammate-telemetry/)

## The pipeline

```
TracingInsights (GitHub)
   │  data.py   both drivers' push laps in practice and qualifying,
   │            each lap resampled to 5 channels x 500 points    →  data/telemetry_grid.npz
   ▼
train.py   train on practice, test on qualifying, five seeds, three baselines
           →  results/scores.json, results/cnn.pt, results/saliency_map.html
model.py   the 1D CNN (11,778 learnable numbers) and saliency
tests/     11 checks on made-up laps: uv run pytest
```

## How to run it

```bash
cd teammate-telemetry
uv run python data.py --drivers NOR PIA --seasons 2023 2024 2025   # add --event British to try one circuit
uv run python train.py
```

## What the data file holds

`data/telemetry_grid.npz` contains these arrays (one row per lap unless noted):

| Array | Shape and meaning |
| --- | --- |
| `X` | (laps, 5, 500) float32: speed, throttle, brake (0 or 1), gear, RPM |
| `xy` | (laps, 2, 500): car position, used to draw the track map |
| `y` | 0 for the first driver given, 1 for the second |
| `session_id` | e.g. `"2024 British Grand Prix Qualifying"` |
| `event` | e.g. `"2024 British Grand Prix"` |
| `team` | team name for each lap |
| `lap_time` | lap time in seconds |
| `drivers` | the two driver codes, in label order |

## The other docs

- [build-log.md](build-log.md): how it was built.
- [how-it-works.md](how-it-works.md): plain English.
- [debugging.md](debugging.md): what to check, especially on the first real run.
- [extending.md](extending.md): next steps.
