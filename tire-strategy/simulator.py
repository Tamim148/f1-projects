"""Step 4: play out pit strategies.

Three levels, each adding something the last one ignores:
  pace_ranking   - one car alone on track, every legal plan, pure arithmetic
  race_plan      - a field of cars that get stuck behind each other and react to each other
  monte_carlo    - random safety cars and lap noise, to see the spread of outcomes
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from data import DRY

MIN_STINT = 5
MAX_AGE = {"SOFT": 31, "MEDIUM": 39, "HARD": 50}  # 99th percentile of stints in 2022-24
MIN_GAP = 0.8      # s between cars running nose to tail (median gap on lap 2, 2022-24)
PACE_STEP = 0.10   # s/lap between neighbours in the pace order (median, 2022-24)
N_CARS = 8
NOISE = 0.4        # s/lap


@dataclass(frozen=True)
class Plan:
    compounds: tuple[str, ...]
    pits: tuple[int, ...]  # the lap at the end of which the car stops

    def __str__(self):
        stops = ", ".join(map(str, self.pits))
        return f"{' > '.join(c.title() for c in self.compounds)} (pit lap {stops})"


@dataclass(frozen=True)
class Race:
    laps: int
    pit_loss: float
    cost: dict  # compound -> cost of a lap at tire age 1..laps, in s versus a new medium

    @classmethod
    def build(cls, model, circuit: str, laps: int, pit_loss: float) -> "Race":
        ages = np.arange(1, laps + 1)
        return cls(laps, pit_loss, {c: model.tire_cost(circuit, c, ages) for c in DRY})


def legal_plans(laps: int, max_stops: int = 2) -> list[Plan]:
    """Every plan using at least two dry compounds (FIA rule), within realistic tire life."""
    plans = []
    for stops in range(1, max_stops + 1):
        step = 1 if stops < 3 else 3  # shortcut: 3-stop plans use a 3-lap grid, refine if they start winning
        grid = range(MIN_STINT, laps - MIN_STINT + 1, step)
        timings = [()]
        for _ in range(stops):
            timings = [t + (p,) for t in timings for p in grid if not t or p - t[-1] >= MIN_STINT]
        for pits in timings:
            lengths = np.diff((0, *pits, laps))
            for tires in product(DRY, repeat=stops + 1):
                if len(set(tires)) > 1 and all(n <= MAX_AGE[c] for n, c in zip(lengths, tires)):
                    plans.append(Plan(tires, pits))
    return plans


def pace_ranking(race: Race, plans: list[Plan]) -> tuple[list[Plan], np.ndarray]:
    """Plans from fastest to slowest for a car alone on track, with seconds lost to tires and pits.

    Fuel is left out because it is the same for every plan. Stint order does not matter here, so
    plans tie; the one that stops earlier goes first.
    """
    total = {c: np.concatenate([[0], np.cumsum(v)]) for c, v in race.cost.items()}
    time = np.array([
        sum(total[c][n] for c, n in zip(p.compounds, np.diff((0, *p.pits, race.laps)))) + race.pit_loss * len(p.pits)
        for p in plans
    ])
    order = sorted(range(len(plans)), key=lambda i: (round(time[i], 6), plans[i].pits))
    return [plans[i] for i in order], time[order]


def lap_costs(race: Race, plans: list[Plan]) -> tuple[np.ndarray, np.ndarray]:
    """(tire cost, pits this lap?) as plans x laps arrays."""
    cost, pits = np.empty((len(plans), race.laps)), np.zeros((len(plans), race.laps), bool)
    for i, p in enumerate(plans):
        edges = (0, *p.pits, race.laps)
        cost[i] = np.concatenate([race.cost[c][:b - a] for c, a, b in zip(p.compounds, edges, edges[1:])])
        pits[i, [x - 1 for x in p.pits]] = True
    return cost, pits


def run_field(race: Race, cost: np.ndarray, pits: np.ndarray, pass_pace: float) -> np.ndarray:
    """Finish times for many versions of a race at once. Inputs are versions x cars x laps.

    Car 0 is the fastest and starts first. A car that catches another is held MIN_GAP behind it
    unless it is at least `pass_pace` s/lap quicker, or the other car is in the pits.
    """
    n, cars, laps = cost.shape
    rows = np.arange(n)
    time = np.tile(np.arange(cars) * MIN_GAP, (n, 1))
    base = np.arange(cars) * PACE_STEP
    for lap in range(laps):
        order = np.argsort(time, axis=1)
        pace = base + cost[:, :, lap]
        new = time + pace + race.pit_loss * pits[:, :, lap]
        for k in range(1, cars):
            me = order[:, k]
            mine, my_pace, my_pit = new[rows, me], pace[rows, me], pits[rows, me, lap]
            for j in range(k):
                other = order[:, j]
                stuck = ~pits[rows, other, lap] & ~my_pit & (pace[rows, other] - my_pace < pass_pace)
                mine = np.where(stuck, np.maximum(mine, new[rows, other] + MIN_GAP), mine)
            new[rows, me] = mine
        time = new
    return time


def race_plan(race: Race, plans: list[Plan], pass_pace: float, place_value: float,
              rounds: int = 4, shortlist: int = 150) -> list[Plan]:
    """Each car's plan once every car has repeatedly switched to its best answer to the others.

    "Best" is finish time plus `place_value` seconds for every car ahead at the flag.
    """
    ranked, _ = pace_ranking(race, plans)
    # The fastest plans of each stop count; hopeless ones are never worth simulating in traffic.
    options = [p for n in sorted({len(p.pits) for p in ranked})
               for p in [q for q in ranked if len(q.pits) == n][:shortlist]]
    cost, pits = lap_costs(race, options)
    choice = np.full(N_CARS, options.index(ranked[0]))
    for _ in range(rounds):
        before = choice.copy()
        for car in range(N_CARS):
            c = np.broadcast_to(cost[choice], (len(options), N_CARS, race.laps)).copy()
            p = np.broadcast_to(pits[choice], c.shape).copy()
            c[:, car], p[:, car] = cost, pits
            finish = run_field(race, c, p, pass_pace)
            ahead = (finish < finish[:, [car]]).sum(axis=1)
            choice[car] = int(np.argmin(finish[:, car] + place_value * ahead))
        if (choice == before).all():
            break
    return [options[i] for i in choice]


def typical(plans: list[Plan]) -> tuple[int, list[float]]:
    """Summarise a field the same way as the real one: usual stop count, median lap of each stop."""
    counts = [len(p.pits) for p in plans]
    n = max(sorted(set(counts)), key=counts.count)
    return n, [float(x) for x in np.median([p.pits for p in plans if len(p.pits) == n], axis=0)]


def monte_carlo(race: Race, plans: list[Plan], sc_chance: float, sc_share: float, sc_laps: int = 4,
                react: int = 10, sims: int = 2000, seed: int = 0) -> np.ndarray:
    """Seconds lost per plan in each simulated race (plans x sims), one car alone on track.

    At most one safety car per race. A stop due within `react` laps of it is pulled forward to
    get the cheaper pit stop. Every plan faces the same random races, so differences are fair.
    """
    rng = np.random.default_rng(seed)
    start = np.where(rng.random(sims) < sc_chance, rng.integers(2, race.laps - 1, sims), 10 * race.laps)
    noise = rng.normal(0, NOISE, (sims, race.laps)).sum(axis=1)
    total = {c: np.concatenate([[0], np.cumsum(v)]) for c, v in race.cost.items()}
    out = np.empty((len(plans), sims))
    for i, plan in enumerate(plans):
        time, last = noise.copy(), np.zeros(sims, int)
        for k, tire in enumerate(plan.compounds):
            if k < len(plan.pits):
                due = np.maximum(plan.pits[k], last + 1)
                cheap = (due >= start) & (due < start + sc_laps)
                pulled = (due >= start + sc_laps) & (due <= start + react) & (start > last)
                due = np.where(pulled, start, due)
                time += race.pit_loss * np.where(cheap | pulled, sc_share, 1.0)
            else:
                due = np.full(sims, race.laps)
            time += total[tire][due - last]
            last = due
        out[i] = time
    return out
