"""Step 5: do the simulated plans match what teams really did?

Run `python backtest.py`. The two traffic settings are tuned on 2023 and 2024, each predicted from
earlier seasons only. 2025 and 2026 are then predicted from 2022-24 with those settings frozen.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

import data
import model
import pitstops
import simulator as sim
from data import ROOT

PASS_PACE = (0.3, 0.6, 1.0, 1.5, 2.5)  # s/lap advantage needed to overtake
PLACE_VALUE = (0.0, 1.0, 3.0, 6.0)     # s of race time one finishing place is worth


def build_races(train_laps, train_stops, target: pd.DataFrame, wear=model.WearModel) -> list[sim.Race]:
    """Simulator inputs for each target race, learned from the training seasons only."""
    fitted = wear().fit(train_laps)
    loss, default_loss, _ = pitstops.pit_loss(train_stops)
    return [sim.Race.build(fitted, r.Circuit, r.RaceLaps, loss.get(r.Circuit, default_loss)) for r in target.itertuples()]


def pace_job(race):
    return sim.typical([sim.pace_ranking(race, sim.legal_plans(race.laps))[0][0]])


def field_job(args):
    race, pass_pace, place_value = args
    return sim.typical(sim.race_plan(race, sim.legal_plans(race.laps), pass_pace, place_value))


def history(past: pd.DataFrame, target: pd.DataFrame) -> list[tuple[int, list[float]]]:
    """Baseline with no simulator: repeat what usually happened at this circuit before."""
    out = []
    for r in target.itertuples():
        h = past[past["Circuit"] == r.Circuit]
        h = h if len(h) else past
        n = int(h["Stops"].mode().iloc[0])
        share = np.median([np.array(x.PitLaps) / x.RaceLaps for x in h[h["Stops"] == n].itertuples()], axis=0)
        out.append((n, [float(s * r.RaceLaps) for s in share]))
    return out


def score(pred, target: pd.DataFrame) -> dict:
    same = [n == s for (n, _), s in zip(pred, target["Stops"])]
    first = np.array([laps[0] - real[0] for (_, laps), real in zip(pred, target["PitLaps"])])
    strict = [s and max(abs(a - b) for a, b in zip(laps, real)) <= 3
              for s, (_, laps), real in zip(same, pred, target["PitLaps"])]
    matched = [a - b for s, (_, laps), real in zip(same, pred, target["PitLaps"]) if s for a, b in zip(laps, real)]
    return {"races": len(target), "stop_count_match": np.mean(same), "all_stops_within_3_laps": np.mean(strict),
            "first_stop_error_laps": np.abs(first).mean(), "first_stop_bias_laps": first.mean(),
            "bias_when_count_matches": float(np.mean(matched)) if matched else None}


def compare(a, b, target: pd.DataFrame, draws: int = 10000) -> dict:
    """First-stop error of `a` minus `b` in laps (negative = a is better), with a 95% bootstrap range."""
    real = np.array([x[0] for x in target["PitLaps"]])
    diff = np.abs([x[1][0] for x in a] - real) - np.abs([x[1][0] for x in b] - real)
    means = np.random.default_rng(0).choice(diff, (draws, len(diff))).mean(axis=1)
    return {"mean": diff.mean(), "low": np.percentile(means, 2.5), "high": np.percentile(means, 97.5)}


def main():
    laps = data.load()
    clean = laps[laps["IsClean"] & ~(laps["GapAhead"] < 1.5)]
    stops = pitstops.stops(laps)
    plans = pitstops.field_plans(laps, stops)
    plans = plans[~plans["RaceId"].isin(data.FORCED_STOPS)].reset_index(drop=True)
    plans["Green"] = plans["SafetyCarShare"] < 0.5  # most stops were not triggered by a safety car

    def before(season, frame):
        return frame[frame["Season"] < season]

    with ProcessPoolExecutor() as pool:
        tune = pd.concat([plans[plans["Season"] == s] for s in data.TRAIN_SEASONS[1:]], ignore_index=True)
        races = [r for s in data.TRAIN_SEASONS[1:]
                 for r in build_races(before(s, clean), before(s, stops), plans[plans["Season"] == s])]
        green = tune["Green"].to_numpy()
        grid = {}
        for pp, pv in product(PASS_PACE, PLACE_VALUE):
            pred = list(pool.map(field_job, [(r, pp, pv) for r in races]))
            grid[(pp, pv)] = score([p for p, g in zip(pred, green) if g], tune[green])
        table = pd.DataFrame(grid).T
        print(table.round(2).to_string())
        pass_pace, place_value = table["first_stop_error_laps"].astype(float).idxmin()
        print(f"chosen: pass_pace={pass_pace}, place_value={place_value}")

        curved = lambda: model.WearModel(curved=True)
        bent = [r for s in data.TRAIN_SEASONS[1:]
                for r in build_races(before(s, clean), before(s, stops), plans[plans["Season"] == s], curved)]
        results, detail, versus = {}, [], {}
        sets = {"tuning_2023_24": (tune, races, None)}
        first_test = data.TRAIN_SEASONS[-1] + 1
        for name, season in (("test_2025", data.TEST_SAME_RULES), ("test_2026", data.TEST_NEW_RULES)):
            t = plans[plans["Season"] == season].reset_index(drop=True)
            sets[name] = (t, build_races(before(first_test, clean), before(first_test, stops), t), before(first_test, plans))
        for name, (t, rs, past) in sets.items():
            preds = {"Pace only": list(pool.map(pace_job, rs)),
                     "Pace + track position": list(pool.map(field_job, [(r, pass_pace, place_value) for r in rs]))}
            if past is None:
                preds["Pace only, curved wear"] = list(pool.map(pace_job, bent))
                preds["Repeat history"] = [x for s in data.TRAIN_SEASONS[1:]
                                           for x in history(before(s, plans), plans[plans["Season"] == s])]
            else:
                preds["Repeat history"] = history(past, t)
            g = t["Green"].to_numpy()
            results[name] = {k: {"green": score([x for x, ok in zip(p, g) if ok], t[g]), "all": score(p, t)}
                             for k, p in preds.items()}
            versus[name] = {k: compare([x for x, ok in zip(preds["Pace + track position"], g) if ok],
                                       [x for x, ok in zip(preds[k], g) if ok], t[g])
                            for k in ("Pace only", "Repeat history")}
            for k, p in preds.items():
                detail += [{"Race": r.RaceId, "Method": k, "Green": r.Green, "RealStops": r.Stops, "RealLaps": r.PitLaps,
                            "SimStops": x[0], "SimLaps": x[1]} for r, x in zip(t.itertuples(), p)]
    for name, r in results.items():
        for which in ("green", "all"):
            print(f"\n{name} ({which})")
            print(pd.DataFrame({k: v[which] for k, v in r.items()}).T.round(2).to_string())
    print("\nTrack position minus the other method, first-stop error in laps (green races):")
    for name, v in versus.items():
        for k, c in v.items():
            print(f"  {name} vs {k}: {c['mean']:+.1f} (95% range {c['low']:+.1f} to {c['high']:+.1f})")
    out = {"pass_pace": pass_pace, "place_value": place_value, "results": results, "track_position_vs": versus}
    (ROOT / "results" / "backtest.json").write_text(json.dumps(out, indent=2, default=float))
    pd.DataFrame(detail).to_json(ROOT / "results" / "backtest_races.json", orient="records", indent=1)


if __name__ == "__main__":
    main()
