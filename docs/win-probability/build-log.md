# Live win probability: how it was built

The code was built on 22 December 2026. The user asked for the code structure only; data and real training come later.

## Decisions

| Decision | Why |
| --- | --- |
| Same data source and seasons (2022 to 2026) as the tire project | Free, already proven, and the tire project's numbers are comparable |
| Grid slot = rank of best qualifying lap; qualifying pace = gap to pole | Needs no second data source. Misses grid penalties (marked `shortcut:` in `data.qualifying`) |
| Winner = first place on the last lap run | Simple and works for races stopped early. Misses penalties given after the flag (`shortcut:` in `data.add_winner`) |
| Wet races kept, with a rain flag | Unlike tire wear, win chances in the rain are part of the question |
| Split by date: train 2022 to 2024, choose on early 2025, test late 2025 and 2026 | From the blueprint. A chronological split mimics real use. Two tests show the effect of the 2026 rule change |
| 22 driver slots per race | 2026 has 11 teams. Empty slots and retired drivers are masked out |
| Softmax across the drivers still running | Chances must add up to 100% each lap and be 0 for retired drivers (from the blueprint) |
| One small GRU shared by all drivers, running forwards only | It learns what a winning race looks like, not names. Forwards only, so lap t never sees later laps |
| Loss = average over every lap of minus the log of the winner's chance | Rewards being right early as well as late |
| LightGBM baseline on single laps, plus a position-only baseline | The GRU must beat both to justify its memory. The position-only baseline has one setting, chosen on validation |
| Three seeds, keep the best on validation | About 100 races is small, so training runs vary |
| Masking uses -1e9 in the loss, not minus infinity | Minus infinity turned gradients into NaN on laps where nobody was running (caught by a test) |

## Problems found while building

- **`LGBMClassifier` needs scikit-learn.** It is now listed in `pyproject.toml`.
- **The winner check crashed on a race with no winner** instead of reporting it. Rewritten.
- **Prediction sent data to the GPU while the model was on the CPU.** It now follows the model's device.
- **An f-string used Python 3.12-only syntax** while the project allows 3.11. Rewritten.

## Tests (12, on generated races)

- **Data and features:**
  - qualifying gap and grid slot;
  - the data checks catching bad tables;
  - gaps and race progress;
  - pit stops counting up;
  - retired drivers and empty slots masked out;
  - the winner slot correct;
  - no race in two splits, and validation before test in time.
- **Probabilities:**
  - chances add up to 1 with exactly 0 for retired drivers, for all three models;
  - the numpy and torch softmax agree;
  - no NaN on empty laps;
  - **the GRU never looks ahead:** changing laps 11 to 20 leaves laps 1 to 10 unchanged.
- **Learning:**
  - the GRU beats a coin flip on generated races where the fastest car usually wins;
  - the whole pipeline writes all output files.

## Not verified yet

Check these on the first real run:

- Whether every race has a qualifying file. Sprint weekends should, but missing ones fall back to "start at the back".
- How often `Position` is missing in race laps. Crossing order is used instead.
- Run time and memory: about 115 races × 78 laps × 22 slots is small.
