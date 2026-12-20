# Teammates from telemetry: debugging

Run every command from `teammate-telemetry/`.

## First real run checklist

1. Run `uv run pytest -q`. All 11 should pass with no download.
2. Try one circuit first:

   ```bash
   uv run python data.py --drivers NOR PIA --seasons 2024 --event British
   ```

   It prints the lap count per driver. Expect a few dozen laps each per event. Zero, or very few, means a filter or a folder name is wrong (see below).
3. Then run all seasons, then `uv run python train.py`.
4. Read `results/scores.json`:
   - If the CNN is about 50%, there is no signal, or a bug. Check that the labels are not shuffled.
   - If the CNN is near 100%, be suspicious. Check whether the lap-time baseline is also high, and whether the two drivers had different parts or setups.

## Common problems

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| "No laps found" | Wrong driver code, or that season's folder names differ | Codes are three capital letters. List the folders (snippet below) |
| Very few laps | The 3% filter (`PUSH`) is too strict, or a field such as `status` is missing | Print the filter result (snippet below). Try `PUSH = 1.05` |
| `AssertionError: ... different cars` | A driver changed team that season, e.g. a mid-season swap | Choose seasons where both were teammates all year, or limit with `--event` |
| `torch.cuda.is_available()` is False | The CPU build was installed | Run `uv sync` from this folder (the `pyproject.toml` points at the CUDA build), then check `uv run python -c "import torch; print(torch.__version__)"` ends in `+cu130` |
| Download is slow | About 30 to 60 KB per lap, thousands of laps | Normal the first time; files are cached in `data/raw/`. Delete a file there to fetch it again |
| Scores swing a lot between seeds | Too few test laps | Add seasons or another pair. Report the range, not the best seed |
| Saliency map looks like noise | Model near chance, or too few laps at that event | Only meaningful when the CNN clearly beats the baselines |

## Useful snippets

```python
# uv run python
import numpy as np
import data

print(data.events(2024)[:5])                                       # event folder names
laps = data.fetch(2024, "British Grand Prix/Qualifying/NOR/laptimes.json")
print(laps.keys())                                                 # which fields exist
print(data.flying_laps(laps))                                      # laps that pass the filters
lap = data.flying_laps(laps)[0][0]
tel = data.fetch(2024, f"British Grand Prix/Qualifying/NOR/{lap}_tel.json")
tel = tel.get("tel", tel)
print(tel.keys(), len(tel["speed"]))
grid = data.resample(tel)
print(None if grid is None else grid[0].shape)                     # (5, 500) if the lap is usable

d = data.load()                                                    # after data.py has run
print(np.unique(d["session_id"], return_counts=True))              # laps per session
```

## Things that would fool the model

Each of these would make the score look better than real driving style justifies:

- One driver ran more practice laps on a different engine mode or fuel load.
- The team brought a new part for only one driver.
- One driver ran more often on a rubbered-in track later in the session.
