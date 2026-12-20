"""Step 1: download two teammates' flying laps and put every lap on the same 500-point grid.

    uv run python data.py --drivers NOR PIA --seasons 2023 2024 2025

Writes data/telemetry_grid.npz. Downloads are cached in data/raw/, so a rerun is quick.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
GRID = ROOT / "data" / "telemetry_grid.npz"

POINTS = 500
CHANNELS = ("speed", "throttle", "brake", "gear", "rpm")
SESSIONS = ("Practice 1", "Practice 2", "Practice 3", "Sprint Qualifying", "Sprint Shootout", "Qualifying")
PUSH = 1.03  # keep laps within 3% of the driver's best in that session: flying laps, not fuel runs or cool-downs


def fetch(season: int, path: str):
    """JSON from the TracingInsights season repo, or None if the file does not exist."""
    file = RAW / str(season) / path
    if not file.exists():
        url = f"https://raw.githubusercontent.com/TracingInsights/{season}/main/{quote(path)}"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=60) as r:
                    body = r.read()
                json.loads(body)  # never cache a truncated file
                break
            except HTTPError as e:
                if e.code == 404:
                    return None
                if attempt == 2:
                    raise
            except (OSError, ValueError):
                if attempt == 2:
                    raise
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(body)
    return json.loads(file.read_text(encoding="utf-8"))


def events(season: int) -> list[str]:
    with urlopen(f"https://api.github.com/repos/TracingInsights/{season}/contents/", timeout=60) as r:
        return [x["name"] for x in json.load(r) if x["type"] == "dir" and x["name"].endswith("Grand Prix")]


def flying_laps(laps: dict) -> list[tuple[int, float, str]]:
    """(lap number, lap time, team) of clean push laps from one driver's laptimes.json."""
    n = len(laps["lap"])
    col = lambda k: laps.get(k, [None] * n)  # older seasons miss some columns
    rows = [
        (int(lap), float(t), team)
        for lap, t, pin, pout, deleted, status, team in zip(
            laps["lap"], laps["time"], col("pin"), col("pout"), col("del"), col("status"), col("team"))
        if t not in (None, "None") and pin in (None, "None") and pout in (None, "None")
        and deleted is not True and str(status) == "1"
    ]
    best = min((t for _, t, _ in rows), default=0)
    return [r for r in rows if r[1] <= PUSH * best]


def resample(tel: dict, points: int = POINTS) -> tuple[np.ndarray, np.ndarray] | None:
    """Channels and x/y on `points` evenly spaced positions around the lap, or None if the lap is incomplete.

    Telemetry comes about 4 times a second, so a fast lap has fewer samples than a slow one.
    Indexing by distance instead of time means point 120 is the same corner for every lap.
    """
    d = np.asarray(tel["rel_distance"], dtype=float)
    if len(d) < 100 or d.min() > 0.02 or d.max() < 0.98 or np.any(np.diff(d) < 0):
        return None
    grid = np.linspace(0, 1, points)
    out = []
    for name in (*CHANNELS, "x", "y"):
        v = np.asarray(tel[name], dtype=float)
        if name == "brake":
            v = (v > 0).astype(float)  # public data is on/off only, sometimes stored as 0/100
        out.append(np.interp(grid, d, v))
    arr = np.stack(out)
    if not np.isfinite(arr).all():
        return None
    return arr[:len(CHANNELS)].astype(np.float32), arr[len(CHANNELS):].astype(np.float32)


def _session_laps(job):
    season, event, session, drivers = job
    found = {d: fetch(season, f"{event}/{session}/{d}/laptimes.json") for d in drivers}
    if any(v is None for v in found.values()):
        return []  # one of them did not run; a one-driver session can only teach the model who was out
    out = []
    for label, driver in enumerate(drivers):
        for lap, lap_time, team in flying_laps(found[driver]):
            tel = fetch(season, f"{event}/{session}/{driver}/{lap}_tel.json")
            grid = resample(tel.get("tel", tel)) if tel else None
            if grid:
                out.append((grid[0], grid[1], label, f"{season} {event} {session}", f"{season} {event}", team, lap_time))
    return out


def build(drivers: list[str], seasons: list[int], only: str | None = None) -> dict:
    jobs = [(s, e, sess, drivers) for s in seasons for e in events(s) if not only or only.lower() in e.lower()
            for sess in SESSIONS]
    with ThreadPoolExecutor(8) as pool:
        rows = [r for part in pool.map(_session_laps, jobs) for r in part]
    if not rows:
        raise SystemExit("No laps found. Check the driver codes (three letters, e.g. NOR) and seasons.")
    x, xy, y, session, event, team, lap_time = zip(*rows)
    data = {"X": np.stack(x), "xy": np.stack(xy), "y": np.array(y, dtype=np.int64), "session_id": np.array(session),
            "event": np.array(event), "team": np.array(team), "lap_time": np.array(lap_time, dtype=np.float32),
            "drivers": np.array(drivers)}
    check(data)
    GRID.parent.mkdir(exist_ok=True)
    np.savez_compressed(GRID, **data)
    return data


def check(data: dict) -> None:
    """The dataset contract every later step relies on."""
    x = data["X"]
    assert x.dtype == np.float32 and x.shape[1:] == (len(CHANNELS), POINTS), x.shape
    assert np.isfinite(x).all()
    assert len({len(v) for k, v in data.items() if k != "drivers"}) == 1, "arrays differ in length"
    assert set(np.unique(data["y"])) <= {0, 1}
    for e in np.unique(data["event"]):
        teams = set(data["team"][data["event"] == e])
        assert len(teams) == 1, f"{e}: drivers were in different cars {teams}, so the car would give them away"


def load() -> dict:
    with np.load(GRID) as f:
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drivers", nargs=2, default=["NOR", "PIA"], help="two teammates' three-letter codes")
    p.add_argument("--seasons", nargs="+", type=int, default=[2023, 2024, 2025])
    p.add_argument("--event", help="only events whose name contains this, e.g. Silverstone's 'British'")
    a = p.parse_args()
    d = build(a.drivers, a.seasons, a.event)
    print(f"{len(d['y'])} laps from {len(np.unique(d['session_id']))} sessions:",
          {name: int((d["y"] == i).sum()) for i, name in enumerate(a.drivers)})
