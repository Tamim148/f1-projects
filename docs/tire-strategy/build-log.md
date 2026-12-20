# Tire strategy: how it was built, A to Z

The project was built on 17 December 2026, in the order below. Each step lists what we did, what we found, and the decision it led to.

## 1. Research

- **We read the blueprint, then checked its sources.**
- **FastF1 now needs a paid login** (see [docs/README.md](../README.md)). This was the biggest change to the plan.
- **We looked at existing projects.**
  - [PitWall](https://github.com/Pranav1011/pitwall) (MIT licence) was the closest match. It used a MixedLM wear model and a Monte Carlo simulator. It matched teams' stop counts in 56% of races, but pitted 6.6 laps later than they did. Its author blamed the missing track position model. That became our planned improvement.
  - TUM's [race-simulation](https://github.com/TUMFTM/race-simulation) is the academic reference: Heilmeier's Monte Carlo work.
- **Papers.** [Cappello and Hoegh, arXiv 2512.00640](https://arxiv.org/abs/2512.00640) found only about 0.05 to 0.06 s per lap of wear, and little difference between hard and medium tires. That matched our numbers.
- **Rules.**
  - A dry race must use at least two different dry compounds.
  - Monaco's mandatory two-stop rule applied in 2025 and was scrapped for 2026.
  - Qatar 2023 and 2025 limited how many laps a tire set could run.

## 2. Decisions with the user

| Question | Decision |
| --- | --- |
| Data | Free TracingInsights data, not a paid F1TV account |
| Goal | Basic version first, then try a track position model to fix the "pits too late" problem |
| Seasons | Train 2022 to 2024. Test 2025 (same car rules) and 2026 (new car rules) separately |
| Product | A Streamlit app plus a README with results |
| Code | Claude writes the code and plain-English docs |

## 3. Data (`data.py`)

- **What we downloaded.** One `session_laptimes.json` and one `session_info.json` per race, 2022 to 2026.
- **Circuits.**
  - Race names move between circuits. In 2026 the "Spanish Grand Prix" is in Madrid (Madring), and Barcelona has its own "Barcelona Grand Prix".
  - So we use the circuit name from `session_info.json`, not the race name.
  - We also take the scheduled lap count from there, because a race stopped early has fewer laps than planned.
- **Clean laps.** A lap counts only if it shows real tire wear:
  - dry tires, in a race with no rain tires used;
  - not lap 1, and not a lap into or out of the pits;
  - track status `1` (green);
  - within 107% of that driver's median in the stint.
- **Gap to the car ahead.** Worked out from when each car crossed the line on the same lap.

## 4. Wear model (`model.py`)

- **The fuel test.** We first fitted lap time against tire age with no fuel term. Hard tires appeared to get faster with age. With a lap-number term (fuel), every tire wore normally. This confirmed the blueprint's warning.
- **Candidates.** We compared six models:
  - age only;
  - adding fuel;
  - adding curved wear;
  - adding per-circuit adjustments;
  - per-circuit with curved wear;
  - LightGBM with age forced to only make tires slower.
- **First mistake: random folds.** We first validated with 10 random race folds. The per-circuit model won there, but did worse on 2025 and 2026. Random folds let it learn from races later than the one being predicted.
  - **Fix:** we switched to predicting each season from earlier ones (2022 → 2023, then 2022 and 2023 → 2024), using training years only.
  - **Result:** per-circuit with ridge strength (`pool`) 10,000 won.
  - We saw the test numbers before switching. The switch was justified on training data alone, and this note records it honestly.
- **Traffic filter.** We kept only laps at least 1.5 s behind the car ahead. This removed about a third of the laps, but traffic laps made tires look 10 to 15% more durable.
- **Curved wear rejected.** It scored slightly better (0.426 against 0.436 s), but the curve bent the wrong way: it said older tires wear more slowly. That is most likely survivorship bias, since only good tires stay out long. In the backtest it predicted strategy no better (6.27 against 6.31 laps), so we kept the straight line.
- **Safety floor.** Wear per lap is never below 0.005 s, so a noisy circuit cannot produce tires that get faster with age.

## 5. Real pit stops (`pitstops.py`)

- **What counts as a stop.** A pit entry where the tires changed, not on lap 1 or 2, and not under a red flag (red flag changes are free).
- **Bug found and fixed: pit lane drive-throughs.**
  - 2024 Qatar and 2025 Canada showed "stops" on three laps in a row.
  - These were cars driven through the pit lane behind the safety car, on the same tires.
  - **Fix:** a stop now needs a new compound or a tire age that does not simply continue.
  - A test covers it.
- **Pit loss.** In-lap plus out-lap, compared with the driver's normal pace. We then subtract the same figure for cars that stayed out, so safety car laps cancel. Green-flag median: 22.1 s. Under a safety car a stop costs about 71% of that.
- **Field plan.** For each race:
  - the most common number of stops among cars that finished at least 90% of the race;
  - the median lap of each stop.

## 6. Simulator (`simulator.py`)

- **Pace only.**
  - Every legal plan (about 17,000 to 21,000 per race) is summed exactly.
  - Fuel is left out because it is the same for every plan.
  - Reversed stint orders tie; the plan with the earlier stop goes first.
- **Track position.**
  - Eight cars start 0.8 s apart and 0.1 s per lap apart in pace. Both figures are 2022 to 2024 medians.
  - A car that catches another is held behind unless it is 1.5 s per lap faster, or the other car pits.
  - Each car repeatedly switches to its best plan, scoring a finishing place as worth a set number of seconds.
- **Monte Carlo.**
  - 2,000 races with at most one random safety car.
  - A stop due within 10 laps of the safety car is moved to it.
  - Every plan sees the same random races.

## 7. Backtest (`backtest.py`) and the main finding

- **Tuning.** 20 settings for track position were tried on 2023 and 2024, each season predicted from earlier ones. Settings were frozen before running 2025 and 2026 once.
- **Races left out of scoring:** wet races, races where most stops came under a safety car (reported separately), and the three races where special rules forced stops.
- **Result.** Track position helped on the tuning years but hurt on both test years. Bootstrap ranges all included zero, so there is no evidence it works. The chosen setting was at the edge of the grid, which is a sign of overfitting.
- **Decision.** We did not retune on the test years. The app uses pace only.
- **Side finding.** "Simple models pit too late" was not consistent. In 2025 the pace simulator was about one lap *early* on average.

## 8. App (`app.py`)

- **What it does.**
  - Pick a race.
  - Adjust pit loss and safety car chance.
  - Compare two plans: a gap chart, and the share of simulated races each plan wins.
  - See the wear curves and the fastest plans.
- **Fixes after looking at screenshots.**
  - The "faster in X% of races" line covered only safety car luck, so a caption now says that.
  - The pit-lap label read like "pit on lap 1".
- **Settings.** The safety car chance for each circuit is blended with the overall rate, because two or three races are too few to trust alone. The theme is fixed to light mode.

## 9. Tests (`tests/test_strategy.py`, 14 checks)

The tests cover:
- the clean-lap rules;
- no race appearing in both training and testing;
- wear always rising with age;
- the model recovering wear we planted in fake data;
- 2023 Hungary read correctly (everyone stopped twice);
- drive-throughs not counted as stops;
- every plan being legal;
- zero wear giving one stop, and heavy wear with cheap stops giving two;
- pace sums matching lap-by-lap sums;
- a slower car holding up a faster one;
- Monte Carlo matching the arithmetic;
- the app running for three races.
