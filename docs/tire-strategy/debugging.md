# Tire strategy: debugging

Run every command from `tire-strategy/`.

## First steps for any problem

```bash
uv run pytest -q          # 14 checks, a few seconds
uv run python model.py    # wear models and numbers; should match results/model_scores.json
```

If the tests pass but a number looks wrong, go through the stages in order: data, wear, pit stops, simulator. Look at the intermediate tables (snippets below) before changing code.

## Common problems

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Changed a cleaning rule in `data.py` and nothing changed | `data.load()` reads the saved `data/laps.parquet` | Run `uv run python data.py` to rebuild it |
| Download fails or hangs | Network, or GitHub API limit (60 requests an hour) | Rerun. Finished files are cached in `data/raw/`; delete a file there to fetch it again |
| A new race is missing | Not yet published upstream, or `data/raw` is stale | Delete that race's folder in `data/raw/<season>/` and rerun `data.py` |
| Test `test_known_race_is_read_correctly` fails | Upstream data or the stop rules changed | Print that race's stops (snippet below) and compare with a race report |
| App shows old numbers | Streamlit caches `prepare()` | Press `C` in the app to clear the cache, or restart it |
| App error about a circuit | A circuit not seen in 2022 to 2024 | Expected: average wear and pit loss are used. If it crashes, check `losses.get` and `wear.tire_cost` |
| Backtest is slow or stuck on Windows | Process pool startup | Must run as `python backtest.py`. The `if __name__ == "__main__"` guard is needed. Takes about 1.5 minutes |
| Strange stop counts in one race | Safety car stops, red flags or drive-throughs | Check `SafetyCarShare` in the field plan and the stop table below |
| Wear is negative or flat at one circuit | Too few laps, so the floor (`MIN_WEAR`) kicks in | Look at that circuit (snippet below). A larger `pool` pulls it toward the average |

## Useful snippets

```python
# uv run python -W ignore
import data, model, pitstops, simulator as sim
d = data.load()

# Why was a lap dropped? Check each condition for one driver in one race.
r = d[(d.RaceId == "2024 Italian Grand Prix") & (d.Driver == "LEC")]
print(r[["Lap", "LapTime", "Compound", "TyreLife", "TrackStatus", "PitIn", "PitOut", "GapAhead", "IsClean"]])

# Real stops and the field plan for one race
st = pitstops.stops(d)
print(st[st.RaceId == "2024 Italian Grand Prix"])
print(pitstops.field_plans(d, st).set_index("RaceId").loc["2024 Italian Grand Prix"])

# Wear the model learned for one circuit
m = model.WearModel().fit(model.split(d)[0])
print({c: m.tire_cost("Monza", c, 1) - m.tire_cost("Monza", c, 0) for c in data.DRY})

# Top plans for one race
race = sim.Race.build(m, "Monza", 53, 25.5)
plans, times = sim.pace_ranking(race, sim.legal_plans(53))
for p, t in list(zip(plans, times))[:5]:
    print(p, round(t - times[0], 1))
```

## Data quirks to remember

- **Missing values.** Upstream files store them as the string `"None"`. `data.py` converts these to NaN.
- **`TrackStatus` combines codes,** for example `"124"`:
  - `1` green;
  - `2` yellow;
  - `4` safety car;
  - `5` red flag;
  - `6` virtual safety car;
  - `7` virtual safety car ending.

  So use `.str.contains`, not `==`, except where green-only (`== "1"`) is intended.
- **Compound names.** `"SOFT"` means the softest tire brought to that race, which is a different rubber at different circuits.
- **Wet races** (any lap on intermediates or wets) are dropped completely from wear and strategy.
- **Stopped races.** A race stopped early has fewer laps than `RaceLaps`; 2022 Japan ran 29 of 53.
