"""Checks that must pass before trusting any number. Run with `uv run pytest`."""
import numpy as np
import pandas as pd
import pytest

import data
import model
import pitstops
import simulator as sim
from data import DRY


@pytest.fixture(scope="module")
def laps():
    return data.load()


@pytest.fixture(scope="module")
def fitted(laps):
    return model.WearModel().fit(model.split(laps)[0])


def flat_race(wear=0.0, pit_loss=22.0, laps=57):
    ages = np.arange(1, laps + 1)
    return sim.Race(laps, pit_loss, {c: wear * ages for c in DRY})


# ---- data ----

def test_clean_laps_are_usable(laps):
    clean = laps[laps["IsClean"]]
    assert clean[["LapTime", "TyreLife", "Compound", "Circuit"]].notna().all().all()
    assert set(clean["Compound"]) == set(DRY)
    assert (clean["Lap"] > 1).all() and (clean["TrackStatus"] == "1").all()
    assert clean["PitIn"].isna().all() and clean["PitOut"].isna().all()


def test_no_race_overlap(laps):
    train, same, new = (set(x["RaceId"]) for x in model.split(laps))
    assert train and same and new
    assert train.isdisjoint(same | new) and same.isdisjoint(new)


def test_flags_reject_pit_slow_and_wet_laps():
    n = 10
    df = pd.DataFrame({
        "RaceId": ["dry"] * n + ["wet"] * n, "Date": "2024-01-01", "Driver": "AAA", "Stint": 1,
        "Lap": list(range(1, n + 1)) * 2, "LapTime": 90.0, "LapEnd": np.arange(2 * n) * 90.0,
        "Compound": ["SOFT"] * n + ["INTERMEDIATE"] + ["SOFT"] * (n - 1), "TyreLife": 5.0,
        "PitIn": np.nan, "PitOut": np.nan, "TrackStatus": "1",
    })
    df.loc[4, "PitIn"] = 1.0
    df.loc[5, "LapTime"] = 120.0
    df.loc[6, "TrackStatus"] = "14"
    out = data.add_flags(df)
    assert list(out.loc[out["IsClean"], "Lap"]) == [2, 3, 4, 8, 9, 10]
    assert not out.loc[out["RaceId"] == "wet", "IsClean"].any()


# ---- wear model ----

def test_tire_wear_monotonic(fitted):
    for circuit in [*fitted.circuits, "a circuit it has never seen"]:
        for c in DRY:
            assert fitted.tire_cost(circuit, c, 20) > fitted.tire_cost(circuit, c, 5)


def test_model_recovers_known_wear():
    rng = np.random.default_rng(0)
    rows = []
    true = {"SOFT": 0.09, "MEDIUM": 0.06, "HARD": 0.03}
    for race in range(6):
        for driver in range(12):
            first, stop = rng.choice(DRY, 2, replace=False), int(rng.integers(12, 40))
            for lap in range(2, 51):
                c, age = (first[0], lap) if lap <= stop else (first[1], lap - stop)
                t = 80 + race + 0.1 * driver - 0.05 * lap + true[c] * age + rng.normal(0, 0.1)
                rows.append((f"r{race}", f"d{driver}", "X", lap, t, c, float(age)))
    df = pd.DataFrame(rows, columns=["RaceId", "Driver", "Circuit", "Lap", "LapTime", "Compound", "TyreLife"])
    m = model.WearModel().fit(df)
    for c, wear in true.items():
        assert m.tire_cost("X", c, 11) - m.tire_cost("X", c, 10) == pytest.approx(wear, abs=0.005)


# ---- real pit stops ----

def test_known_race_is_read_correctly(laps):
    """2023 Hungary: all 19 cars that count as finishers changed tires exactly twice."""
    plans = pitstops.field_plans(laps, pitstops.stops(laps)).set_index("RaceId")
    race = plans.loc["2023 Hungarian Grand Prix"]
    assert race["Stops"] == 2 and race["Agree"] == 1.0


def test_driving_through_the_pits_is_not_a_stop():
    n = 10
    df = pd.DataFrame({
        "RaceId": "r", "Season": 2024, "Circuit": "X", "Driver": "AAA", "RaceLaps": n, "Lap": range(1, n + 1),
        "LapTime": 90.0, "IsClean": True, "WetRace": False, "TrackStatus": "1", "Compound": "HARD",
        "TyreLife": np.arange(1.0, n + 1), "Stint": 1, "PitIn": np.nan, "PitOut": np.nan,
    })
    df.loc[4, "PitIn"], df.loc[5, "PitOut"] = 1.0, 2.0
    assert pitstops.stops(df).empty
    df.loc[5:, "TyreLife"] = np.arange(1.0, 6)  # same compound, new set
    assert list(pitstops.stops(df)["Lap"]) == [5]


# ---- simulator ----

def test_plans_are_legal():
    for p in sim.legal_plans(57):
        edges = np.diff((0, *p.pits, 57))
        assert len(set(p.compounds)) >= 2 and edges.sum() == 57
        assert all(sim.MIN_STINT <= n <= sim.MAX_AGE[c] for n, c in zip(edges, p.compounds))


def test_simulator_zero_deg():
    best = sim.pace_ranking(flat_race(), sim.legal_plans(57))[0][0]
    assert len(best.pits) == 1


def test_heavy_wear_and_cheap_stops_add_a_stop():
    best = sim.pace_ranking(flat_race(wear=0.2, pit_loss=5), sim.legal_plans(57))[0][0]
    assert len(best.pits) == 2


def test_pace_time_matches_lap_by_lap_sum():
    race, plans = flat_race(wear=0.07), sim.legal_plans(57)[::500]
    ranked, times = sim.pace_ranking(race, plans)
    cost, pits = sim.lap_costs(race, ranked)
    assert np.allclose(cost.sum(axis=1) + pits.sum(axis=1) * race.pit_loss, times)


def test_slower_car_ahead_holds_up_a_faster_one():
    race = flat_race(laps=20)
    cost, pits = np.zeros((1, 2, 20)), np.zeros((1, 2, 20), bool)
    cost[0, 0] = 0.6  # car 0 is slower than car 1 by 0.5 s/lap but starts ahead
    stuck = sim.run_field(race, cost, pits, pass_pace=1.0)[0]
    free = sim.run_field(race, cost, pits, pass_pace=0.3)[0]
    assert stuck[1] == pytest.approx(stuck[0] + sim.MIN_GAP)
    assert free[1] < free[0]


def test_monte_carlo_agrees_with_arithmetic_and_rewards_safety_cars():
    race, plans = flat_race(wear=0.07), sim.legal_plans(57)[::2000]
    ranked, times = sim.pace_ranking(race, plans)
    calm = sim.monte_carlo(race, ranked, sc_chance=0, sc_share=0.5)
    assert np.allclose(calm.mean(axis=1), times, atol=0.3)
    assert np.allclose(np.diff(calm, axis=0), np.diff(times)[:, None])  # same luck for every plan
    assert sim.monte_carlo(race, ranked, 1.0, 0.5).mean() < calm.mean()


# ---- app ----

def test_app_runs_for_several_races():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(data.ROOT / "app.py"), default_timeout=120).run()
    races = app.selectbox[0].options
    for race in ("2026 Spanish Grand Prix", "2025 Monaco Grand Prix", "2024 Italian Grand Prix"):
        assert race in races
        app.selectbox[0].set_value(race).run()
        assert not app.exception
