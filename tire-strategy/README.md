# F1 tire wear and pit strategy

How fast does each F1 tire wear out, and when should a car stop for new ones? This project learns tire wear from three seasons of real races, simulates every legal one-stop and two-stop plan, and checks the answers against what teams did in two seasons it never saw.

![The app comparing two plans](results/app.png)

## Results

Trained on 2022 to 2024. Tested on 2025 (same car rules) and 2026 (new car rules). These are dry races where most stops were not triggered by a safety car.

| Method | 2025: right number of stops (16 races) | 2025: first stop off by | 2026: right number of stops (10 races) | 2026: first stop off by |
| --- | ---: | ---: | ---: | ---: |
| **Pace simulator** | **12 of 16** | 6.8 laps | **7 of 10** | **4.8 laps** |
| Pace + track position | 11 of 16 | 7.8 laps | 4 of 10 | 8.3 laps |
| Repeat what happened here before | 10 of 16 | **6.1 laps** | 7 of 10 | 6.1 laps |
| Always one stop | 11 of 16 | | 4 of 10 | |

Across both years the simulator got the number of stops right in 19 of 26 races, against 17 for repeating history and 15 for always guessing one stop. That is a small lead on a small sample. Scores that include safety car races are in [results/backtest.json](results/backtest.json).

### What I found

1. **Without a fuel correction, hard tires seem not to wear at all.** Cars burn fuel and get faster each lap, which hides the wear. After the correction, a soft loses about 0.084 s per lap, a medium 0.055 and a hard 0.047.
2. **Laps in traffic make tires look better than they are.** Keeping only laps at least 1.5 s behind the next car raises the wear estimates by 10 to 15%.
3. **Adding track position did not help.** Simple simulators are said to stop too late because they ignore rivals. I built a version where eight cars hold each other up and react to each other's stops. It looked better on the tuning seasons (5.2 laps off, down from 6.3) and worse on both test seasons. Every difference was within the 95% bootstrap range, so there is no evidence that it works. The app uses the pace simulator.

## Run it

You need [uv](https://docs.astral.sh/uv/). The cleaned lap data is included.

```bash
uv run streamlit run app.py    # the app
uv run pytest                  # 14 checks
uv run python model.py         # compare tire wear models
uv run python backtest.py      # compare simulated and real strategies, a few minutes
uv run python data.py          # optional: download the laps again
```

## How it works

| File | Job |
| --- | --- |
| [data.py](data.py) | Downloads 115 races and flags laps that show real tire wear |
| [model.py](model.py) | Estimates wear per tire and circuit, with fuel removed |
| [pitstops.py](pitstops.py) | Measures real stops, time lost, safety cars and each race's typical plan |
| [simulator.py](simulator.py) | Ranks plans on pace, simulates a field of cars, and adds random safety cars |
| [backtest.py](backtest.py) | Compares the simulated plans with the real ones |
| [app.py](app.py) | The interactive page |

[docs/tire-strategy](../docs/tire-strategy/README.md) explains each step, how it was built, how to debug it and how to extend it, without assuming any machine learning knowledge.

**Model.** Lap time is a driver's race pace, plus fuel, plus a tire offset, plus wear times tire age. Each circuit has its own adjustment, pulled toward the average by a ridge penalty. I chose settings by predicting each season from earlier ones. LightGBM and a curved wear model were also tested ([scores](results/model_scores.json)). The curved one fitted lap times slightly better, but it said old tires wear more slowly, probably because drivers only stay out on tires that are holding up, and it did not predict strategy any better.

## Limits

- It assumes a clear track, dry weather, and no damage or penalties.
- On 2026 lap times, the per-circuit model was slightly worse than one average for all circuits (0.520 s against 0.508 s per lap). The new cars may treat tires differently at each track.
- "Soft" is a different rubber from race to race, and the data does not say which one was used.
- It considers at most two stops. A few real races needed three.
- Matching the teams is not proof of the best strategy, because teams make mistakes too.
- 2023 Qatar, 2025 Monaco and 2025 Qatar are left out of the scores because special rules forced extra stops.

## Data and credits

Lap data comes from the season repositories by [TracingInsights](https://github.com/TracingInsights), which republish official F1 timing data. [PitWall](https://github.com/Pranav1011/pitwall) and TUM's [race-simulation](https://github.com/TUMFTM/race-simulation) inspired the approach; no code was copied. This is an unofficial, non-commercial project with no link to Formula 1.
