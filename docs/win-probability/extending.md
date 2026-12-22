# Live win probability: ideas for next steps

## Easy

1. **Scores by stage of the race.** Report log loss for the first, middle and last thirds of each race. Early laps are where models differ most.
2. **Calibration for LightGBM too.** Call `calibration_chart` with its chances and compare the two charts.
3. **Replay famous races.** For example, run `--replay "2025 Dutch Grand Prix"` and save several charts for the README.

## Medium

4. **Official grids.** Take starting grids, including penalties, from the [Jolpica API](https://api.jolpi.ca/ergast/f1/) instead of qualifying order. Replace `data.qualifying` and keep its columns.
5. **Team form.** Add each team's average finishing position over its last 3 races before this one (only earlier races, to avoid leakage).
6. **Probability smoothing.** Fit a temperature on validation, dividing the scores by one number, to improve calibration without retraining.
7. **A Streamlit app** with a race picker and the replay chart, like the tire project's app.

## Hard

8. **Drivers looking at each other.** The GRU reads each driver alone, and only the final softmax compares them. A small attention layer across drivers on each lap could let it notice battles between cars.
9. **Strategy-aware features.** Use the tire project's wear model to add "expected seconds lost to tires over the remaining laps" per driver.
10. **Live mode.** Feed laps from OpenF1's live API (paid tier) into `predict_gru` during a race.

## Where each kind of change goes

| Change | File |
| --- | --- |
| New source column | `data.COLUMNS` and `data.race_frame` |
| New feature | `features.FEATURES` and `add_features`. Tensors and models adapt automatically |
| Model shape | `model.WinGRU` |
| Splits, training, scores, charts | `train.py` |

Add a test in `tests/test_win_probability.py` for each new rule. Keep `test_gru_never_looks_ahead` passing.
