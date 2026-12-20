# Teammates from telemetry: ideas for next steps

## Easy

1. **More pairs.** Run with `--drivers LEC HAM --seasons 2025 2026` (Ferrari) and compare scores across teams. Rename `results/` between runs, because each run overwrites it.
2. **One circuit, two years.** Train on 2024 and test on 2025 at the same circuit. This needs a new split in `train.split`, for example by season.
3. **Per-event scores.** Break the test score down by event to see where the drivers differ most.

## Medium

4. **More channels.** The telemetry also has `acc_x`, `acc_y` (cornering and braking forces) and `drs`. Add them to `CHANNELS` in `data.py`; the model adapts automatically.
5. **Leave-one-event-out testing.** Train on all events except one and test on it, repeated for each event. This answers "does style carry over to a new circuit?"
6. **Grad-CAM.** A smoother alternative to saliency, using the last convolution layer. Compare both maps.
7. **Race laps.** Add clean race laps (see the tire project's `IsClean` rules) for many more examples, but fuel and tire wear then vary.

## Hard

8. **More than two drivers.** Classify all 20 drivers, then show the confusion matrix. If the car matters more than style, teammates will be confused with each other most.
9. **Pace removed.** Train on laps scaled to the same lap time, or give the network lap time explicitly, to separate style from speed.
10. **A small web page.** Let the user pick a lap and see the network's guess with the saliency map, like the tire project's Streamlit app.

## Where each kind of change goes

| Change | File |
| --- | --- |
| Which laps, sessions or channels | `data.py` (`SESSIONS`, `PUSH`, `CHANNELS`, `flying_laps`) |
| Network shape | `model.TelemetryCNN` |
| Splits, baselines, training, plots | `train.py` |

Add a test in `tests/test_telemetry.py` for each new rule.
