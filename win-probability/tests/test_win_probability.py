"""Run with `uv run pytest`. Uses made-up races, so no download and no GPU is needed."""
import numpy as np
import pandas as pd
import pytest
import torch

import data
import train
from baseline import LightGBMWin, position_only
from features import FEATURES, add_features, to_tensors
from model import WinGRU, masked_softmax, win_loss


def fake_race(race_id: str, date: str, rng, drivers=20, laps=30, retire=True) -> pd.DataFrame:
    """Each car has a fixed pace; the fastest usually wins. One car retires halfway."""
    pace = 90 + rng.normal(0, 0.4, drivers)
    rows = []
    t = np.arange(drivers) * 0.5  # start in grid order
    order = np.argsort(pace + rng.normal(0, 0.3, drivers))  # qualifying is a noisy view of pace
    grid = np.empty(drivers)
    grid[order] = np.arange(1, drivers + 1)
    t = (grid - 1) * 0.5
    for lap in range(1, laps + 1):
        t = t + pace + rng.normal(0, 0.2, drivers)
        for d in range(drivers):
            if retire and d == drivers - 1 and lap > laps // 2:
                continue
            rows.append({"Driver": f"D{d:02d}", "Lap": lap, "LapTime": pace[d], "LapEnd": t[d], "Compound": "MEDIUM",
                         "TyreLife": lap, "PitIn": np.nan, "PitOut": np.nan, "TrackStatus": "1", "Rain": False,
                         "GridPos": grid[d], "QualiGap": pace[d] - pace.min()})
    df = pd.DataFrame(rows)
    df["Position"] = df.groupby("Lap")["LapEnd"].rank(method="first")
    df["RaceId"], df["Season"], df["Date"], df["RaceLaps"] = race_id, int(date[:4]), date, laps
    return data.add_winner(df)


def fake_season_table(per_season=6, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    races = []
    for season in (2022, 2023, 2024, 2025, 2026):
        for k in range(per_season):
            races.append(fake_race(f"{season} Fake {k} Grand Prix", f"{season}-{3 + k:02d}-15", rng))
    return pd.concat(races, ignore_index=True)


@pytest.fixture(scope="module")
def table():
    df = fake_season_table()
    data.check(df)
    return add_features(df)


# ---- data and features ----

def test_qualifying_gap_and_grid():
    q = data.qualifying({"drv": ["A", "A", "B", "C"], "time": [80.5, 80.1, 80.3, "None"]}).set_index("Driver")
    assert q.loc["A", "GridPos"] == 1 and q.loc["B", "GridPos"] == 2
    assert q.loc["B", "QualiGap"] == pytest.approx(0.2)
    assert "C" not in q.index


def test_check_catches_bad_tables():
    df = fake_race("r", "2024-01-01", np.random.default_rng(0))
    data.check(df)
    with pytest.raises(AssertionError, match="exactly one winner"):
        data.check(df.assign(Winner=False))
    with pytest.raises(AssertionError, match="same lap twice"):
        data.check(pd.concat([df, df.head(1)]))


def test_features_describe_the_race(table):
    lap = table[(table["RaceId"] == table["RaceId"].iloc[0]) & (table["Lap"] == 10)]
    leader = lap.loc[lap["position"].idxmin()]
    assert leader["gap_to_leader"] == 0 and leader["gap_to_car_ahead"] == 0
    assert (lap["gap_to_leader"] >= 0).all()
    assert lap["progress"].iloc[0] == pytest.approx(10 / 30) and lap["laps_left"].iloc[0] == 20
    assert not table[FEATURES].isna().any().any()


def test_pit_stops_count_up():
    df = fake_race("r", "2024-01-01", np.random.default_rng(0))
    df.loc[(df["Driver"] == "D00") & df["Lap"].isin([8, 20]), "PitIn"] = 1.0
    f = add_features(df).set_index(["Driver", "Lap"])
    assert [f.loc[("D00", lap), "pit_stops"] for lap in (7, 8, 19, 20, 30)] == [0, 1, 1, 2, 2]


def test_tensors_mask_retired_drivers(table):
    t = to_tensors(table)
    assert t["X"].shape[1:] == (30, 22, len(FEATURES))
    retired = t["drivers"][0].index("D19")
    assert t["active"][0, 14, retired] and not t["active"][0, 15:, retired].any()
    assert not t["active"][0, :, 20:].any()  # only 20 cars, so slots 21-22 stay empty
    winner = table[(table["RaceId"] == t["race"][0]) & table["Winner"]]["Driver"].iloc[0]
    assert t["drivers"][0][t["winner"][0]] == winner


def test_no_race_overlap(table):
    parts = train.split(table)
    ids = {k: set(v["RaceId"]) for k, v in parts.items()}
    assert set(ids) == {"train", "validation", "test_2025", "test_2026"}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert ids[a].isdisjoint(ids[b]), (a, b)
    assert parts["validation"]["Date"].max() < parts["test_2025"]["Date"].min()


# ---- probabilities ----

def test_win_probs_sum_to_one(table):
    t = to_tensors(table)
    x, _, _ = train.standardise(t["X"], t["active"])
    for probs in (position_only(t, 1.0), LightGBMWin().fit(table).predict(table),
                  train.predict_gru(WinGRU(len(FEATURES)), dict(t, X=x))):
        running = t["active"].any(axis=-1)
        assert np.allclose(probs.sum(axis=-1)[running], 1, atol=1e-5)
        assert (probs[~t["active"]] == 0).all()  # retired and empty slots


def test_masked_softmax_torch_matches_numpy():
    scores = np.random.default_rng(0).normal(size=(3, 4, 5)).astype(np.float32)
    active = np.random.default_rng(1).random((3, 4, 5)) > 0.3
    active[0, 0] = False  # a lap with nobody running
    a = masked_softmax(scores, active)
    b = masked_softmax(torch.from_numpy(scores), torch.from_numpy(active)).numpy()
    assert np.allclose(a, b, atol=1e-6) and (a[0, 0] == 0).all()


def test_loss_has_no_nan_on_empty_laps():
    model = WinGRU(len(FEATURES))
    x = torch.randn(2, 10, 22, len(FEATURES))
    active = torch.zeros(2, 10, 22, dtype=torch.bool)
    active[:, :6, :20] = True  # the races end after lap 6; laps 7-10 are padding
    loss = win_loss(model(x), active, torch.tensor([0, 3]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_gru_never_looks_ahead():
    """Changing laps 11-20 must not change any prediction for laps 1-10."""
    model = WinGRU(len(FEATURES)).eval()
    x = torch.randn(1, 20, 22, len(FEATURES))
    later = x.clone()
    later[:, 10:] = torch.randn_like(later[:, 10:])
    with torch.no_grad():
        assert torch.allclose(model(x)[:, :10], model(later)[:, :10])


# ---- learning ----

def test_gru_learns_and_beats_a_coin_flip(table):
    parts = train.split(table)
    t = {k: to_tensors(v) for k, v in parts.items()}
    x, mean, std = train.standardise(t["train"]["X"], t["train"]["active"])
    tr = dict(t["train"], X=x)
    va = dict(t["validation"], X=train.standardise(t["validation"]["X"], t["validation"]["active"], mean, std)[0])
    model = train.fit_gru(tr, va, epochs=40)
    s = train.score(train.predict_gru(model, va), va)
    assert s["log_loss"] < np.log(20) * 0.6  # a coin flip between 20 cars scores log(20)
    assert s["accuracy"] > 0.5


def test_whole_pipeline_writes_results(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "LAPS", tmp_path / "laps.parquet")
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "EPOCHS", 5)
    fake_season_table(per_season=4).to_parquet(data.LAPS)
    train.main(seeds=1)
    for name in ("scores.json", "gru.pt", "calibration.html", "replay.html"):
        assert (tmp_path / "results" / name).exists()
