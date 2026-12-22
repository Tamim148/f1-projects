"""Step 1: download every race lap and each driver's qualifying pace, as one table.

    uv run python data.py

Writes data/race_laps.parquet: one row per driver per lap. Downloads are cached in data/raw/.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
LAPS = ROOT / "data" / "race_laps.parquet"
SEASONS = (2022, 2023, 2024, 2025, 2026)

COLUMNS = {"drv": "Driver", "lap": "Lap", "time": "LapTime", "pos": "Position", "sesT": "LapEnd",
           "compound": "Compound", "life": "TyreLife", "pin": "PitIn", "pout": "PitOut", "status": "TrackStatus",
           "wR": "Rain"}
NUMERIC = ["Lap", "LapTime", "Position", "LapEnd", "TyreLife", "PitIn", "PitOut"]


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


def qualifying(laps: dict | None) -> pd.DataFrame:
    """Each driver's best qualifying lap: gap to pole in seconds, and rank as the grid slot."""
    if not laps:
        return pd.DataFrame(columns=["Driver", "GridPos", "QualiGap"])
    q = pd.DataFrame({"Driver": laps["drv"], "t": pd.to_numeric(pd.Series(laps["time"]).replace("None", np.nan))})
    best = q.groupby("Driver")["t"].min().dropna()
    # shortcut: grid = qualifying order, so grid penalties and pit-lane starts are missed; use official grids if needed
    return pd.DataFrame({"Driver": best.index, "GridPos": best.rank(method="first").to_numpy(),
                         "QualiGap": (best - best.min()).to_numpy()})


def race_frame(season: int, event: str) -> pd.DataFrame | None:
    laps = fetch(season, f"{event}/Race/session_laptimes.json")
    info = fetch(season, f"{event}/Race/session_info.json")
    if not laps or not info:
        return None
    df = pd.DataFrame({new: laps[old] for old, new in COLUMNS.items()}).replace("None", np.nan)
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric)
    df["TrackStatus"] = df["TrackStatus"].astype(str)
    df["Rain"] = df["Rain"].astype(bool)
    df = df.merge(qualifying(fetch(season, f"{event}/Qualifying/session_laptimes.json")), on="Driver", how="left")
    df["Season"] = season
    df["RaceId"] = f"{season} {event}"
    df["Date"] = info["session_info"]["StartDate"][:10]
    df["RaceLaps"] = int(info["total_laps"])
    return add_winner(df)


def add_winner(df: pd.DataFrame) -> pd.DataFrame:
    """The winner is the car in first place on the last lap run.

    shortcut: penalties given after the flag are not applied; correct by hand if a result was changed.
    """
    last = df[df["Lap"] == df["Lap"].max()]
    winner = last.loc[last["Position"].idxmin(), "Driver"] if last["Position"].notna().any() \
        else last.loc[last["LapEnd"].idxmin(), "Driver"]
    return df.assign(Winner=df["Driver"] == winner)


def check(df: pd.DataFrame) -> None:
    """The table contract every later step relies on."""
    need = ["RaceId", "Season", "Date", "Driver", "Lap", "RaceLaps", "LapEnd", "Winner", "GridPos", "QualiGap"]
    assert not (missing := set(need) - set(df.columns)), f"missing columns {missing}"
    winners = df[df["Winner"]].groupby("RaceId")["Driver"].nunique().reindex(df["RaceId"].unique(), fill_value=0)
    assert (winners == 1).all(), f"races without exactly one winner: {list(winners[winners != 1].index)}"
    assert not df.duplicated(["RaceId", "Driver", "Lap"]).any(), "a driver has the same lap twice"


def build() -> pd.DataFrame:
    jobs = [(s, e) for s in SEASONS for e in events(s)]
    with ThreadPoolExecutor(8) as pool:
        frames = [f for f in pool.map(lambda j: race_frame(*j), jobs) if f is not None]
    df = pd.concat(frames, ignore_index=True).sort_values(["Date", "RaceId", "Lap", "LapEnd"], ignore_index=True)
    check(df)
    LAPS.parent.mkdir(exist_ok=True)
    df.to_parquet(LAPS, index=False)
    return df


def load() -> pd.DataFrame:
    df = pd.read_parquet(LAPS)
    check(df)
    return df


if __name__ == "__main__":
    d = build()
    print(d.groupby("Season").agg(races=("RaceId", "nunique"), laps=("Lap", "size")))
