# Telling F1 teammates apart from telemetry

Two drivers in the same car, on the same track, in the same session. Can a neural network tell from speed, throttle, brake, gear and RPM alone which one is driving? Because the car is the same, any difference it finds should come from driving style, such as braking points and how early the driver gets back on the throttle.

> **Status:** the code is finished and tested on generated laps. It has not been run on real laps yet, so there are no results yet.

## How it works

| File | Job |
| --- | --- |
| [data.py](data.py) | Downloads both drivers' flying laps and puts each lap on 500 evenly spaced points around the track |
| [model.py](model.py) | A small 1D convolutional network (1D CNN), plus saliency (which points changed the answer) |
| [train.py](train.py) | Trains on practice, tests on qualifying, compares with baselines, and draws a track map |

The full write-up, including how it was built, how to debug it and how to extend it, is in [docs/teammate-telemetry](../docs/teammate-telemetry/README.md).

**Data.** The data is fetched from the free per-season repositories by [TracingInsights](https://github.com/TracingInsights). FastF1 now needs a paid F1TV account. A lap is kept only if it has a valid time, does not start or end in the pits, has no deleted time, is run under green flags, and is within 3% of that driver's best in the session.

**Why a distance grid.** Telemetry arrives about four times a second, so a faster lap has fewer samples. Placing every lap on the same 500 positions means point 120 is the same corner for every lap.

**Splits.** Practice laps train the model and qualifying laps test it. A fifth of the practice sessions are held back to decide when to stop training. Laps from the same session are never split across train and test, because they share weather and track conditions.

**Fair comparisons.** The CNN has to beat three simpler models:

1. Always guessing the driver with more laps.
2. Lap time alone. If this works well, the network may be learning who is faster rather than how they drive.
3. A logistic regression on the raw telemetry.

**Checks.** Each channel is scaled using training laps only. The pipeline refuses to run if the two drivers were in different cars at any event. Scores are balanced accuracy (accuracy averaged over the two drivers) over five random seeds.

## Run it

You need [uv](https://docs.astral.sh/uv/). On an NVIDIA RTX 50-series card, the CUDA build of PyTorch is installed automatically.

```bash
uv run pytest                                   # 11 checks on generated laps, no download
uv run python data.py --drivers NOR PIA --seasons 2023 2024 2025
uv run python train.py                          # writes results/scores.json and results/saliency_map.html
```

To try one circuit first, add `--event British` to the data step.

## Known limits

- **Car differences.** Teammates' cars can still differ, through setup, new parts or engine modes. A model can learn those as easily as driving style.
- **Brake data.** Public brake data is only on or off, so it shows when a driver brakes but not how hard.
- **Telemetry rate.** About four samples a second gives roughly one point every 20 to 25 metres at high speed. Fine details of corner entry are lost.
- **Practice and qualifying differ.** Fuel and engine modes differ, so the test is deliberately hard.
- **Per-session pace.** The lap-time baseline uses pace relative to the session's best, which assumes both drivers ran at the same time.

Data: official F1 timing via TracingInsights. Unofficial, non-commercial project, not affiliated with Formula 1.
