"""Step 2: describe each driver's situation at the end of every lap, using only what was known then."""
import numpy as np
import pandas as pd

COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
FEATURES = [
    "position", "laps_left", "progress", "gap_to_leader", "gap_to_car_ahead",
    "tyre_life", "pit_stops", "is_pit_in_lap", "is_pit_out_lap",
    "safety_car", "virtual_safety_car", "rain", "grid_position", "quali_gap",
    *(f"tire_{c.lower()}" for c in COMPOUNDS),
]
MAX_DRIVERS = 22  # 2026 has 11 teams


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["RaceId", "Lap", "LapEnd"]).copy()
    lap = [df["RaceId"], df["Lap"]]
    # Fall back to crossing order when the position is missing.
    order = df.groupby(["RaceId", "Lap"])["LapEnd"].rank(method="first")
    df["position"] = df["Position"].fillna(order)
    df["laps_left"] = df["RaceLaps"] - df["Lap"]
    df["progress"] = df["Lap"] / df["RaceLaps"]
    df["gap_to_leader"] = (df["LapEnd"] - df.groupby(lap)["LapEnd"].transform("min")).fillna(0)
    df["gap_to_car_ahead"] = df.groupby(lap)["LapEnd"].diff().fillna(0)
    df["tyre_life"] = df["TyreLife"].fillna(0)
    df["is_pit_in_lap"] = df["PitIn"].notna().astype(float)
    df["is_pit_out_lap"] = df["PitOut"].notna().astype(float)
    df["pit_stops"] = df.groupby(["RaceId", "Driver"])["is_pit_in_lap"].cumsum()
    df["safety_car"] = df["TrackStatus"].astype(str).str.contains("4").astype(float)
    df["virtual_safety_car"] = df["TrackStatus"].astype(str).str.contains("[67]").astype(float)
    df["rain"] = df["Rain"].astype(float)
    # No qualifying time (crash, penalty): treat as starting at the back.
    df["grid_position"] = df["GridPos"].fillna(MAX_DRIVERS)
    df["quali_gap"] = df["QualiGap"].fillna(df["QualiGap"].max() if df["QualiGap"].notna().any() else 5.0)
    for c in COMPOUNDS:
        df[f"tire_{c.lower()}"] = (df["Compound"] == c).astype(float)
    df[FEATURES] = df[FEATURES].astype(float)
    return df


def to_tensors(df: pd.DataFrame, columns: list[str] = FEATURES) -> dict:
    """Races as arrays for the GRU.

    X (races, laps, drivers, features), active (races, laps, drivers), winner (races,) = driver slot.
    A driver is active on every lap they completed; after retiring, they are masked out.
    """
    races = list(dict.fromkeys(df["RaceId"]))
    t_max = int(df["Lap"].max())
    x = np.zeros((len(races), t_max, MAX_DRIVERS, len(columns)), np.float32)
    active = np.zeros((len(races), t_max, MAX_DRIVERS), bool)
    winner = np.zeros(len(races), np.int64)
    drivers = []
    for i, (race, g) in enumerate(df.groupby("RaceId", sort=False)):
        names = sorted(g["Driver"].unique())
        assert len(names) <= MAX_DRIVERS, f"{race}: {len(names)} drivers"
        slot = g["Driver"].map({d: k for k, d in enumerate(names)}).to_numpy()
        t = g["Lap"].to_numpy(int) - 1
        x[i, t, slot] = g[columns].to_numpy(np.float32)
        active[i, t, slot] = True
        winner[i] = names.index(g.loc[g["Winner"], "Driver"].iloc[0])
        drivers.append(names)
    return {"X": x, "active": active, "winner": winner, "race": races, "drivers": drivers}
