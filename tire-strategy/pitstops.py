"""Step 3: what really happened in the pits - stops, time lost, safety cars, and the field's plan."""
import numpy as np
import pandas as pd

from data import DRY


def stops(df: pd.DataFrame) -> pd.DataFrame:
    """One row per real tire change in a dry race, with the time it cost."""
    df = df[~df["WetRace"]].sort_values(["RaceId", "Driver", "Lap"])
    who = [df["RaceId"], df["Driver"]]
    nxt = df.groupby(["RaceId", "Driver"])[["Lap", "LapTime", "TrackStatus", "Compound", "TyreLife"]].shift(-1)
    pace = df["LapTime"].where(df["IsClean"]).groupby(who).transform("median")
    # Two-lap time (in-lap + out-lap) compared with this driver's own normal pace.
    df = df.assign(Extra=df["LapTime"] + nxt["LapTime"] - 2 * pace)
    is_in_lap = df["PitIn"].notna()
    just_stopped = df["PitOut"].notna()
    next_pits = is_in_lap.groupby(who).shift(-1, fill_value=False)
    # What the same two laps cost cars that stayed out, so safety car laps cancel.
    stayed = df[~is_in_lap & ~just_stopped & ~next_pits].groupby(["RaceId", "Lap"])["Extra"].median()
    # Same compound and an age that just ticks up means the car only drove through the pit lane.
    changed = (nxt["Compound"] != df["Compound"]) | (nxt["TyreLife"] != df["TyreLife"] + 1)
    both = df["TrackStatus"] + nxt["TrackStatus"].fillna("")
    out = df.assign(Next=nxt["Compound"], Both=both)[
        is_in_lap & changed & nxt["Compound"].isin(DRY)
        & (df["Lap"] > 2)                       # lap 1-2 changes are damage, not strategy
        & ~both.str.contains("5")               # red flag: the change is free
    ]
    out = out.join(stayed.rename("Stayed"), on=["RaceId", "Lap"])
    return pd.DataFrame({
        "Season": out["Season"], "RaceId": out["RaceId"], "Circuit": out["Circuit"], "Driver": out["Driver"],
        "Lap": out["Lap"].astype(int), "RaceLaps": out["RaceLaps"], "From": out["Compound"], "To": out["Next"],
        "Age": out["TyreLife"], "SafetyCar": out["TrackStatus"].str.contains("[46]"), "Loss": out["Extra"] - out["Stayed"],
    }).reset_index(drop=True)


def pit_loss(st: pd.DataFrame) -> tuple[pd.Series, float, float]:
    """(green-flag loss per circuit, loss for an unseen circuit, safety car loss as a share of green)."""
    st = st[st["Loss"].between(5, 60)]  # outside this it is a repair or a timing glitch
    green = st[~st["SafetyCar"]]
    per = green.groupby("Circuit")["Loss"].agg(["median", "size"])
    per = per.loc[per["size"] >= 10, "median"]
    sc = st[st["SafetyCar"]].join(per.rename("Green"), on="Circuit").dropna(subset="Green")
    return per, float(per.median()), float((sc["Loss"] / sc["Green"]).median())


def safety_cars(df: pd.DataFrame) -> pd.DataFrame:
    """Per dry race: first lap a full or virtual safety car was out, and for how many laps (0 = none)."""
    df = df[~df["WetRace"]]
    # Half the field must see it, so one lapped car's odd status does not count.
    out = df["TrackStatus"].str.contains("[46]").groupby([df["RaceId"], df["Lap"]]).mean().gt(0.5)
    rows = []
    for race, flags in out.groupby(level=0):
        laps = flags[flags].index.get_level_values(1).to_numpy()
        n = 1 + int(np.argmax(np.append(np.diff(laps) > 1, True))) if len(laps) else 0
        rows.append({"RaceId": race, "Start": int(laps[0]) if n else 0, "Length": n})
    info = df.groupby("RaceId").agg(Season=("Season", "first"), Circuit=("Circuit", "first"), RaceLaps=("RaceLaps", "first"))
    return pd.DataFrame(rows).join(info, on="RaceId")


def field_plans(df: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """The typical plan per dry race: most common stop count, and the median lap of each stop."""
    rows = []
    for race, g in df[~df["WetRace"]].groupby("RaceId"):
        n_laps = int(g["RaceLaps"].iloc[0])
        finishers = g.groupby("Driver")["Lap"].max().loc[lambda s: s >= 0.9 * n_laps].index
        mine = st[(st["RaceId"] == race) & st["Driver"].isin(finishers)].sort_values("Lap")
        per = mine.groupby("Driver")["Lap"].apply(list)
        counts = per.str.len().reindex(finishers, fill_value=0)
        n = int(counts.mode().iloc[0])
        if n == 0:
            continue  # every change came under a red flag, so there was no strategy to compare
        laps = np.median(np.array(per[counts.reindex(per.index) == n].tolist()), axis=0)
        sc = mine[mine["Driver"].isin(counts[counts == n].index)]["SafetyCar"].mean()
        rows.append({"RaceId": race, "Season": int(g["Season"].iloc[0]), "Circuit": g["Circuit"].iloc[0],
                     "RaceLaps": n_laps, "Stops": n, "PitLaps": [float(x) for x in laps],
                     "Agree": float((counts == n).mean()), "SafetyCarShare": float(sc)})
    return pd.DataFrame(rows)
