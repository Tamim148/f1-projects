# Live win probability: debugging

Run every command from `win-probability/`.

## First real run checklist

1. Run `uv run pytest -q`. All 12 should pass with no download.
2. Run `uv run python data.py`. It prints races and laps per season; expect about 22 to 24 races a season. `data.check()` stops the run if a race has no winner or a duplicated lap.
3. Spot-check winners against a known result (snippet below).
4. Run `uv run python train.py` and read the printed tables:
   - Log loss should be well below about 3.0, which is an even guess across 20 cars.
   - If the GRU does not beat LightGBM, that is a real finding, not a bug. Write it down.
   - Look at `results/calibration.html` and `results/replay.html`.

## Common problems

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `races without exactly one winner` | No position or lap end data on the last lap, or a race file cut short | Look at that race's last lap (snippet below) |
| A winner is wrong | A penalty after the flag, or a race stopped early | Fix that race's winner in `data.add_winner`, and note it |
| `scikit-learn is required for lightgbm.sklearn` | Dependencies are out of date | `uv sync` |
| `not at the same device` | Model and data on different devices | `predict_gru` follows the model's device; build new code the same way |
| NaN loss | Minus infinity in a mask during training | Use -1e9 as `win_loss` does. `test_loss_has_no_nan_on_empty_laps` should catch it |
| GRU stops after a few epochs and scores poorly | Validation set too small and noisy | Expected with about 10 races. Compare against the 2025 test before deciding anything |
| Replay chart is empty | Wrong race name | Names look like `"2026 British Grand Prix"`. List them with the snippet below |
| `AssertionError: ... drivers` in `to_tensors` | More than 22 drivers in one race (reserve drivers) | Raise `MAX_DRIVERS` in `features.py` |

## Useful snippets

```python
# uv run python
import data
from features import add_features, to_tensors

df = data.load()
print(sorted(df["RaceId"].unique())[:10])                         # race names
print(df[df["Winner"]].groupby("RaceId")["Driver"].first().tail(10))  # spot-check winners
race = df[df["RaceId"] == "2024 British Grand Prix"]
print(race[race["Lap"] == race["Lap"].max()].sort_values("Position")[["Driver", "Position", "LapEnd"]])

f = add_features(df)
print(f[f["RaceId"] == "2024 British Grand Prix"].query("Lap == 20")[["Driver", "position", "gap_to_leader", "pit_stops", "safety_car"]])
t = to_tensors(f[f["RaceId"] == "2024 British Grand Prix"])
print(t["X"].shape, t["active"].sum(axis=-1)[0][:5])              # drivers running on the first laps
```

## Things that would fool the model

Each of these would make the score look better than it should:

- **Using a feature that is only known later,** such as final pit stop count or finishing position. Every feature must be computable from laps 1 to t.
- **Mixing laps of one race across splits.** The split is by race date.
- **Choosing settings on the test races.** Settings are chosen on early 2025 only.
