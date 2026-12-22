# How it works, in plain English

## The question

TV graphics show a "win probability" during a race. After each lap we want a chance for every driver, and the chances must add up to 100%.

## 1. The data (`data.py`)

For every race we download each driver's laps: position, lap time, when they crossed the line, tires, pit stops, track status (safety car) and rain. From qualifying we take each driver's best lap. The winner is whoever was first on the last lap.

## 2. Describing each lap (`features.py`)

For each driver at the end of each lap we record 19 numbers:

- **The race so far:** position, laps left, how far through the race we are, gap to the leader, gap to the car ahead.
- **Tires and pits:** tire type, tire age, stops made, whether this lap is into or out of the pits.
- **Conditions:** safety car, virtual safety car, rain.
- **Pace before the race:** grid slot and gap to pole in qualifying. This is how the model knows which cars are fast, without learning driver names.

Only things known at that moment are used. Using the final result would be **data leakage**: the model would be cheating.

## 3. Turning scores into chances (`model.py`, `masked_softmax`)

Each model gives every driver a score. **Softmax** turns scores into chances that add up to 100%: a higher score means a bigger share. Drivers who have retired are left out (**masked**), so their chance is exactly 0.

## 4. The models

1. **Position only** (`baseline.py`). No learning: the leader gets the biggest share, P2 less, and so on. A single setting controls how steeply it falls.
2. **LightGBM** (`baseline.py`). A decision-tree model that looks at one lap at a time and asks "does this look like a winner?". This is a strong, fast baseline.
3. **GRU** (`model.py`). A **recurrent neural network** that reads a driver's race lap by lap and keeps a short memory. It can learn things like "has been closing the gap for five laps" or "has already made the one stop they need".

   The same small network reads every driver. It only runs **forwards**, so at lap 20 it has seen laps 1 to 20 and nothing later, just as in a live race.

## 5. Training (`train.py`)

The GRU is trained to give the real winner a high chance on every lap. The loss is the average of minus the log of the winner's chance, which punishes confident mistakes hardest.

After each pass through the training races we check the early-2025 races and keep the best version. This is **early stopping**. We train three times with different random starts and keep the best on those same races.

## 6. Scoring

- **Log loss:** lower is better. Guessing evenly between 20 cars scores about 3.0.
- **Brier score:** the squared distance between the chances and what happened. Lower is better.
- **Accuracy:** how often the favourite won. It is misleading on its own, so it is only a side number.
- **Calibration:** group every prediction, for example all the "about 30%" ones, and check that about 30% of those drivers won. The chart in `results/calibration.html` should hug the diagonal.

**Class imbalance:** only 1 of about 20 drivers wins. That is why we never use plain "right or wrong" per driver: guessing "nobody wins" would be 95% right and useless.

## Questions you could be asked

1. *Why not split laps randomly?* Laps of the same race are almost identical, so the model would see the answer.
2. *Why does the GRU need to beat LightGBM?* If a model with no memory does as well, the memory adds nothing, and the simpler model wins.
3. *Why softmax across drivers instead of one probability per driver?* Separate probabilities could add up to 140% or 60%. Softmax makes the chances compete.
4. *How do you know it is not cheating?* A test changes future laps and checks that past predictions stay the same.
