# Tire wear and pit strategy: overview

**Question:** how fast does each F1 tire wear out, and when should a car stop for new ones?

**Answer in one paragraph.** We learn wear per tire and circuit from 2022 to 2024 race laps, with the fuel effect removed. A simulator then checks every legal one-stop and two-stop plan. On 2025 and 2026 races it had never seen, it got the number of stops right in 19 of 26 green races. Repeating history got 17 and always guessing one stop got 15. A version that also modelled track position did worse on the test years. The app uses the simple version.

**Code:** [tire-strategy/](../../tire-strategy/). **App:** `uv run streamlit run app.py` from that folder.

## The pipeline

```
TracingInsights (GitHub)
   │  data.py        download 2022-26 races, flag clean laps  →  data/laps.parquet (committed, 2.3 MB)
   ▼
model.py        tire wear per compound and circuit              →  results/model_scores.json
pitstops.py     real stops, time lost, safety cars, field plans
   ▼
simulator.py    rank every plan; multi-car field; Monte Carlo
   ▼
backtest.py     simulated vs real plans, 2025 and 2026          →  results/backtest.json, backtest_races.json
app.py          the interactive page
tests/          14 checks: uv run pytest
```

## Key numbers

| What | Value | Where it comes from |
| --- | --- | --- |
| Races and laps | 115 races, 128,206 laps, 93,410 clean | `data.py` |
| Wear in seconds per lap of tire age | soft 0.084, medium 0.055, hard 0.047 | `model.py`, clear-air laps from 2022 to 2024 |
| Typical pit stop | 22.1 s green flag; about 71% of that under a safety car | `pitstops.pit_loss` |
| Traffic settings chosen on 2023 and 2024 | overtaking needs 1.5 s per lap; a place is worth 6 s | `backtest.py` |
| Results | see the table in [tire-strategy/README.md](../../tire-strategy/README.md) | `results/backtest.json` |

## The other docs

- [build-log.md](build-log.md): how it was built and why.
- [how-it-works.md](how-it-works.md): plain-English walkthrough.
- [debugging.md](debugging.md): when things break.
- [extending.md](extending.md): next steps.
