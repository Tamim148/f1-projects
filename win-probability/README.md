# Live F1 win probability

After every lap of a Grand Prix, how likely is each driver to win? This project answers that with a recurrent neural network (a GRU) that reads the race lap by lap, compared against LightGBM and a no-learning baseline.

> **Status:** the code is finished and tested on generated races. It has not been run on real races yet, so there are no results yet.

## How it works

| File | Job |
| --- | --- |
| [data.py](data.py) | Downloads every race lap and qualifying pace for 2022 to 2026, and marks the winner |
| [features.py](features.py) | Describes each driver at the end of each lap: position, gaps, tires, pit stops, safety car, rain, grid, qualifying pace |
| [baseline.py](baseline.py) | Two simpler models: chances by position only, and LightGBM on single laps |
| [model.py](model.py) | The GRU, plus the step that turns scores into chances adding up to 100% |
| [train.py](train.py) | Trains, scores on unseen races, and draws a calibration chart and a race replay |

The full write-up, including how it was built, how to debug it and how to extend it, is in [docs/win-probability](../docs/win-probability/README.md).

**Splits.** Races are split by date, never by lap:

| Races | Used for |
| --- | --- |
| 2022 to 2024 | Training |
| 2025 before July | Choosing settings |
| 2025 from July | Test, same car rules as training |
| 2026 | Test, new car rules |

**Scores** cover every lap of every race:

- **Log loss:** how surprised the model was by the real winner.
- **Brier score:** how far its chances were from what happened.
- **Accuracy:** how often its favourite won, also reported for the first half of races only.
- **Calibration chart:** do drivers given 30% win about 30% of the time?

## Run it

You need [uv](https://docs.astral.sh/uv/). A GPU is used if one is found, but it is not required.

```bash
uv run pytest                                          # 12 checks on generated races, no download
uv run python data.py                                  # download about 115 races
uv run python train.py                                 # results/ scores, model, calibration and replay charts
uv run python train.py --replay "2026 British Grand Prix"
```

## Known limits

- **Grid.** The starting grid is taken from qualifying order, so grid penalties are missed.
- **Post-race penalties.** A result changed after the flag is not applied.
- **Few winners.** About 100 training races means about 100 winners. A big network would memorise them, so the GRU is small.
- **Team strength.** The model learns how leaders, gaps and pace look. It does not know which team is strong this year except through qualifying pace.

Data: official F1 timing via [TracingInsights](https://github.com/TracingInsights). Unofficial, non-commercial project, not affiliated with Formula 1.
