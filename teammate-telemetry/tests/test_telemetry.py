"""Run with `uv run pytest`. Uses made-up laps, so no download is needed."""
import numpy as np
import pytest
import torch

import data
import train
from model import TelemetryCNN, saliency


def fake_tel(n=300, start=0.0, end=1.0, brake_scale=1):
    d = np.linspace(start, end, n)
    return {"rel_distance": d.tolist(), "speed": (200 + 100 * np.sin(6 * d)).tolist(), "throttle": (d * 100).tolist(),
            "brake": (brake_scale * (np.sin(20 * d) > 0.9)).tolist(), "gear": np.full(n, 6).tolist(),
            "rpm": np.full(n, 11000).tolist(), "x": np.cos(6.28 * d).tolist(), "y": np.sin(6.28 * d).tolist()}


def fake_dataset(n_sessions=10, laps=20, seed=0):
    """Driver 1 brakes 10 points later before every corner: a style difference the CNN should find."""
    rng = np.random.default_rng(seed)
    corners = np.arange(40, 500, 60)
    x, y, sess = [], [], []
    for s in range(n_sessions):
        name = f"2025 Fake Grand Prix {'Qualifying' if s >= n_sessions - 2 else f'Practice {s}'}"
        for i in range(laps):
            label = i % 2
            lap = rng.normal(0, 0.3, (5, 500)).astype(np.float32)
            for c in corners + 10 * label:
                lap[2, c:c + 8] += 2.0
                lap[0, c:c + 8] -= 1.0
            x.append(lap), y.append(label), sess.append(name)
    n = len(y)
    return {"X": np.stack(x), "y": np.array(y), "session_id": np.array(sess), "event": np.full(n, "2025 Fake Grand Prix"),
            "team": np.full(n, "McLaren"), "lap_time": rng.normal(90, 0.3, n).astype(np.float32),
            "xy": np.zeros((n, 2, 500), np.float32), "drivers": np.array(["AAA", "BBB"])}


def test_cnn_input_shape():
    grid, xy = data.resample(fake_tel())
    assert grid.shape == (5, 500) and xy.shape == (2, 500) and grid.dtype == np.float32
    assert np.isfinite(grid).all()


def test_brake_becomes_on_off():
    grid, _ = data.resample(fake_tel(brake_scale=100))
    assert grid[2].min() == 0 and grid[2].max() == 1  # 0/100 input must not leak through as 100


def test_incomplete_laps_are_dropped():
    assert data.resample(fake_tel(start=0.3)) is None
    assert data.resample(fake_tel(end=0.8)) is None
    assert data.resample(fake_tel(n=20)) is None


def test_flying_laps_keep_only_clean_push_laps():
    laps = {"lap": [1, 2, 3, 4, 5, 6], "time": [95.0, 80.0, 80.5, 120.0, 80.2, "None"],
            "pin": ["None", "None", "None", "None", 1.0, "None"], "pout": ["None"] * 6,
            "del": [False, False, True, False, False, False], "status": ["1"] * 6, "team": ["McLaren"] * 6}
    assert [lap for lap, _, _ in data.flying_laps(laps)] == [2]


def test_dataset_contract_catches_mistakes():
    d = fake_dataset()
    data.check(d)
    bad = dict(d, team=d["team"].copy())
    bad["team"][0] = "Red Bull"
    with pytest.raises(AssertionError, match="different cars"):
        data.check(bad)
    with pytest.raises(AssertionError):
        data.check(dict(d, X=np.where(np.arange(500) == 3, np.nan, d["X"]).astype(np.float32)))


def test_no_session_overlap():
    d = fake_dataset()
    tr, va, te = train.split(d)
    groups = [set(d["session_id"][i]) for i in (tr, va, te)]
    assert all(groups)
    assert groups[0].isdisjoint(groups[1] | groups[2]) and groups[1].isdisjoint(groups[2])
    assert all("Qualifying" in s for s in groups[2])
    assert len(tr) + len(va) + len(te) == len(d["y"])


def test_standardise_uses_training_laps_only():
    d = fake_dataset()
    tr, _, te = train.split(d)
    x = d["X"].copy()
    x[te] += 100  # wildly different test laps must not shift the scaling
    z = train.standardise(x, tr)
    assert np.allclose(z[tr].mean(axis=(0, 2)), 0, atol=1e-4)
    assert z[te].mean() > 50


def test_model_output_and_saliency_shapes():
    m = TelemetryCNN()
    x = torch.randn(4, 5, 500)
    assert m(x).shape == (4, 2)
    assert saliency(m, x).shape == (4, 500)


def test_cnn_learns_a_real_style_difference():
    d = fake_dataset()
    tr, va, te = train.split(d)
    x = train.standardise(d["X"], tr)
    model = train.fit(x, d["y"], tr, va, epochs=30)
    acc = (train.predict(model, x[te]) == d["y"][te]).mean()
    assert acc > 0.9, acc
    # Lap time carries no signal here, so that baseline must be near a coin flip.
    assert train.baselines(d, x, tr, te)["logistic regression on lap time"] < 0.75


def test_saliency_map_points_at_the_corners():
    d = fake_dataset()
    tr, va, te = train.split(d)
    x = train.standardise(d["X"], tr)
    model = train.fit(x, d["y"], tr, va, epochs=30)
    fig = train.saliency_map(model, d, x, te)
    weight = np.asarray(fig.data[0].marker.color)
    corners = np.zeros(500, bool)
    for c in np.arange(40, 500, 60):
        corners[c:c + 18] = True
    assert weight[corners].mean() > weight[~corners].mean()


def test_whole_pipeline_writes_results(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "GRID", tmp_path / "grid.npz")
    monkeypatch.setattr(train, "ROOT", tmp_path)
    np.savez_compressed(data.GRID, **fake_dataset())
    train.main(seeds=1)
    for name in ("scores.json", "cnn.pt", "saliency_map.html"):
        assert (tmp_path / "results" / name).exists()
