"""Step 1: download race laps and keep only the ones that show real tire wear.

Run `python data.py` to rebuild data/laps.parquet (about 115 races, a minute or two).
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
LAPS = ROOT / "data" / "laps.parquet"

TRAIN_SEASONS = (2022, 2023, 2024)
TEST_SAME_RULES = 2025
TEST_NEW_RULES = 2026
SEASONS = (*TRAIN_SEASONS, TEST_SAME_RULES, TEST_NEW_RULES)
DRY = ("SOFT", "MEDIUM", "HARD")

# Races where extra rules forced the number of stops, so the teams' choice was not free.
FORCED_STOPS = {
    "2023 Qatar Grand Prix": "18-lap limit per tire set",
    "2025 Monaco Grand Prix": "two stops were mandatory",
    "2025 Qatar Grand Prix": "25-lap limit per tire set",
}

COLUMNS = {
    "drv": "Driver", "team": "Team", "lap": "Lap", "time": "LapTime", "compound": "Compound",
    "life": "TyreLife", "stint": "Stint", "pos": "Position", "status": "TrackStatus",
    "pin": "PitIn", "pout": "PitOut", "sesT": "LapEnd", "wTT": "TrackTemp",
}
NUMERIC = ["Lap", "LapTime", "TyreLife", "Stint", "Position", "PitIn", "PitOut", "LapEnd", "TrackTemp"]


def _list_races(season: int) -> list[str]:
    with urlopen(f"https://api.github.com/repos/TracingInsights/{season}/contents/", timeout=60) as r:
        return [x["name"] for x in json.load(r) if x["type"] == "dir" and x["name"].endswith("Grand Prix")]


def _fetch(season: int, race: str, name: str) -> dict:
    path = RAW / str(season) / race / name
    if not path.exists():
        url = f"https://raw.githubusercontent.com/TracingInsights/{season}/main/" + quote(f"{race}/Race/{name}")
        for attempt in range(3):
            try:
                with urlopen(url, timeout=60) as r:
                    body = r.read()
                json.loads(body)  # never cache a truncated file
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return json.loads(path.read_text(encoding="utf-8"))


def _race_frame(job: tuple[int, str]) -> pd.DataFrame:
    season, race = job
    laps = _fetch(season, race, "session_laptimes.json")
    info = _fetch(season, race, "session_info.json")
    df = pd.DataFrame({new: laps[old] for old, new in COLUMNS.items()}).replace("None", np.nan)
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric)
    meeting = info["session_info"]["Meeting"]
    df["Season"] = season
    df["RaceId"] = f"{season} {race}"
    df["Circuit"] = meeting["Circuit"]["ShortName"]  # race names move between circuits, this does not
    df["Date"] = info["session_info"]["StartDate"][:10]
    df["RaceLaps"] = int(info["total_laps"])
    return df


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add the gap to the car ahead, WetRace, and IsClean (a lap fit for measuring wear)."""
    df = df.sort_values(["Date", "RaceId", "Lap", "LapEnd"], ignore_index=True)
    df["TrackStatus"] = df["TrackStatus"].astype(str)
    # Seconds behind whoever crossed the line just before, on the same lap number.
    df["GapAhead"] = df.groupby(["RaceId", "Lap"])["LapEnd"].diff()
    df["WetRace"] = df["Compound"].isin(["INTERMEDIATE", "WET"]).groupby(df["RaceId"]).transform("any")
    ok = (
        df["Compound"].isin(DRY) & ~df["WetRace"] & (df["Lap"] > 1)
        & df["LapTime"].notna() & df["TyreLife"].notna()
        & df["PitIn"].isna() & df["PitOut"].isna()
        & (df["TrackStatus"] == "1")
    )
    stint_median = df["LapTime"].where(ok).groupby([df["RaceId"], df["Driver"], df["Stint"]]).transform("median")
    df["IsClean"] = ok & (df["LapTime"] < 1.07 * stint_median)
    return df


def build() -> pd.DataFrame:
    jobs = [(s, r) for s in SEASONS for r in _list_races(s)]
    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(_race_frame, jobs))
    df = add_flags(pd.concat(frames, ignore_index=True))
    LAPS.parent.mkdir(exist_ok=True)
    df.to_parquet(LAPS, index=False)
    return df


def load() -> pd.DataFrame:
    return pd.read_parquet(LAPS) if LAPS.exists() else build()


if __name__ == "__main__":
    d = build()
    print(d.groupby("Season").agg(races=("RaceId", "nunique"), laps=("Lap", "size"), clean=("IsClean", "sum")))
