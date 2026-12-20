# How it works, in plain English

Read this next to the code. Each section matches one file and ends with a question you could be asked in an interview.

## The problem

Tires get slower as they age. New tires are quick, but changing them costs about 22 seconds. Stop too often and you waste time in the pits. Stop too rarely and you crawl around on worn tires. The goal is the plan with the lowest total.

## 1. Cleaning the laps (`data.py`)

We start with about 128,000 laps and keep about 93,000. A lap is dropped if its time says nothing about tire wear:

- Lap 1 starts from a standstill.
- Laps into and out of the pits include slow pit lane driving.
- Laps under yellow flags or a safety car are slow on purpose.
- Races where anyone used rain tires are a different problem.
- Laps more than 7% slower than usual for that stint are mistakes or traffic.

The wear model then also skips laps within 1.5 seconds of the car ahead. A car stuck behind another is driving at the other car's speed, not its own.

> **Why not keep all the data?** More data only helps if it measures the thing you care about. Keeping traffic laps made tires look 10 to 15% more durable than they are.

## 2. Learning tire wear (`model.py`)

Two things happen at once during a race. Tires wear, which makes the car slower. Fuel burns off, which makes it lighter and faster. If you plot lap time against tire age, they nearly cancel, and hard tires look as if they never wear.

We can separate them because drivers stop at different times. On lap 30, one car has 5-lap-old tires and another has 30-lap-old tires, but both have burned about the same fuel. The model is a **linear regression**, which finds the numbers that best fit:

`lap time = driver's pace + fuel x lap number + tire offset + wear x tire age`

**Driver's pace** is removed by subtracting each driver's average in that race. Otherwise the model would mostly learn that some cars are fast.

**Circuits** differ: Bahrain is hard on tires and Monaco is gentle. But with only two or three races per circuit, separate estimates would be shaky. So each circuit gets its own adjustment that is pulled toward the overall average. This is called **ridge regression** or **partial pooling**. The setting `pool` controls how hard it pulls.

**Choosing between models** uses only past seasons to predict the next one, because that is how the model would be used. 2025 and 2026 stay locked away until the end.

> **Why not use a neural network or LightGBM?** I tried LightGBM. It was slightly worse on the validation seasons (0.444 against 0.436 seconds per lap), and a simple wear number per tire is easier to check and simulate.

> **The curved model had a lower error. Why not use it?** It claimed old tires wear more slowly. The likely cause is **survivorship bias**: drivers only stay out when their tires are still good, so we never see the bad old ones. It also did no better at predicting strategy.

## 3. Reading real pit stops (`pitstops.py`)

To know what a stop costs, we compare a driver's lap in and lap out with their normal pace, then subtract the same figure for cars that stayed out. The subtraction matters under a safety car, when everyone is slow.

We also record the typical plan for each race: the most common number of stops, and the median lap for each one. That is the answer key for the backtest.

## 4. Simulating strategies (`simulator.py`)

**Pace only.** List every legal plan, about 20,000 per race, and add up tire cost and pit stops for each. The lowest total wins. Fuel is ignored because it is the same for every plan.

**Track position.** Eight cars start nose to tail. A car that catches another gets stuck unless it is much faster. Each car keeps switching to its best answer to the others until they mostly settle. This captures the **undercut**: stopping before a rival to use fresh tires and jump ahead.

**Monte Carlo.** Run the race 2,000 times with a safety car at random moments. A stop under a safety car is cheaper because everyone else is slow. Every plan faces the same 2,000 races, so no plan wins by luck.

## 5. Checking against reality (`backtest.py`)

The track position version has two settings we cannot measure directly: how much faster a car must be to overtake, and how much a place is worth. We tried 20 combinations on 2023 and 2024 and kept the best.

It looked like an improvement. Then we ran it on 2025 and 2026, and it did worse than the simple version. With 20 tries on 31 races, the best one can win by luck. That is **overfitting**.

We did not go back and adjust it until the test looked good, because then 2025 and 2026 would no longer be a fair test.

> **So the idea failed?** We can only say there is no evidence that it helps. With 16 and 10 test races, the uncertainty is larger than the difference. The **bootstrap** shows this: resample the races thousands of times and see how much the answer moves. Every range included zero.

## Try it yourself

1. In the app, pick 2025 Japan, then 2026 Abu Dhabi. One prediction is right and one is wrong. What might the model be missing in Abu Dhabi?
2. Move "Time lost per pit stop" down until a two-stop plan wins. Why does that happen?
3. In `data.py`, change `1.07` to `1.03` and run `uv run python data.py` and then `uv run python model.py`. What happens to the wear numbers, and why?
