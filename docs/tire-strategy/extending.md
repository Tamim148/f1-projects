# Tire strategy: ideas for next steps

Ordered from easiest to hardest. Each idea says which file to change. Rule for all of them: decide on training years only, then run `backtest.py` once to see whether it helped.

## Easy

1. **Add 2025 to training once 2027 races exist.** Change `TRAIN_SEASONS`, `TEST_SAME_RULES` and `TEST_NEW_RULES` in `data.py`, then rebuild. Remember that 2026 introduced new car rules: try training on 2026 only and compare.
2. **Three-stop plans.** `legal_plans(max_stops=3)` already exists but uses a 3-lap grid (see the `shortcut:` comment). Pass `max_stops=3` in `backtest.py` and `app.py` and check that run time stays reasonable.
3. **Put the app online** with [Streamlit Community Cloud](https://streamlit.io/cloud). Point it at `tire-strategy/app.py`. The committed parquet means no download is needed.
4. **Show each driver's real stops** in the app next to the simulated ones. The data is in `pitstops.stops()`.

## Medium

5. **Tire names by rubber.** Map soft, medium and hard to Pirelli's C1 to C6 for each race, from Pirelli's race previews, by adding a table in `data.py`. This lets wear be shared between circuits that use the same rubber.
6. **Track temperature.** `TrackTemp` is already in the data. Add `wear × temperature` columns in `WearModel._base`, then validate with `forward_error`.
7. **Wear uncertainty in the Monte Carlo.** Currently only safety car luck varies. Draw a wear scale per simulated race (for example ±20%) so the app's win percentages become honest.
8. **Plans that react.** The Monte Carlo pulls stops forward for a safety car. It could also add a stop when a safety car arrives late in a long stint.

## Hard

9. **Track position, done better.** Our version tuned two settings on 31 races and overfitted. Ideas:
   - measure overtaking difficulty per circuit from position changes in the data, instead of tuning it;
   - use more training seasons;
   - score only first-stop timing at circuits where overtaking is hard.
10. **Driver-specific wear.** Add driver × tire age terms, kept small with the ridge penalty. Useful for "should Leclerc do one stop?" questions.
11. **Live mode.** During a race, refit with that race's laps so far, then re-rank the remaining plans every lap. OpenF1 live data costs €9.90 a month.

## Where each kind of change goes

| Change | File |
| --- | --- |
| What counts as a usable lap | `data.add_flags` |
| What the wear model looks at | `model.WearModel._base` |
| What counts as a stop, and pit loss | `pitstops.py` |
| Race rules, plan search, race simulation | `simulator.py` |
| How plans are scored against reality | `backtest.score` |

Add a test in `tests/test_strategy.py` for every new rule.
