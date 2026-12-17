"""Step 2: learn how many seconds per lap each tire loses as it ages.

Run `python model.py` to compare candidate models and write results/model_scores.json.

Every model is judged on *shape*: each driver's average pace in a race is subtracted first, so a
model gets no credit for knowing that a Red Bull is quick or that Monaco is slow.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import data
from data import DRY, ROOT

MIN_WEAR = 0.005  # s/lap floor: a tire never gets faster with age, whatever a noisy circuit says


def demean(values, df: pd.DataFrame):
    """Subtract each driver's own average in each race."""
    return values - values.groupby([df["RaceId"], df["Driver"]]).transform("mean")


class WearModel:
    """Lap time = driver's race pace + fuel effect + tire offset + wear x tire age.

    Each circuit gets its own adjustment, pulled toward the all-circuit average by `pool`
    (ridge penalty), so a circuit with little data stays close to the average.
    """

    def __init__(self, pool: float = 10000.0, fuel: bool = True, per_circuit: bool = True, curved: bool = False):
        self.pool, self.fuel, self.per_circuit, self.curved = pool, fuel, per_circuit, curved

    def _base(self, df: pd.DataFrame) -> pd.DataFrame:
        x = {}
        for c in DRY:
            on = (df["Compound"] == c).astype(float)
            if c != "MEDIUM":  # offsets are relative to a new medium
                x[f"offset_{c}"] = on * 10  # x10 keeps the penalty comparable to the age columns
            x[f"wear_{c}"] = on * df["TyreLife"]
            if self.curved:
                x[f"curve_{c}"] = on * df["TyreLife"] ** 2 / 30
        if self.fuel:
            x["fuel"] = df["Lap"].astype(float)
        return pd.DataFrame(x, index=df.index)

    def _design(self, df: pd.DataFrame) -> pd.DataFrame:
        base = self._base(df)
        if not self.per_circuit:
            return base
        parts = [base]
        for circuit in self.circuits:
            parts.append(base.mul((df["Circuit"] == circuit).astype(float), axis=0).add_prefix(f"{circuit}|"))
        return pd.concat(parts, axis=1)

    def fit(self, df: pd.DataFrame) -> "WearModel":
        self.circuits = sorted(df["Circuit"].unique())
        x = demean(self._design(df), df)
        y = demean(df["LapTime"], df).to_numpy()
        penalty = np.array([self.pool if "|" in c else 1e-6 for c in x.columns]) * 10
        a = x.to_numpy()
        self.coef = pd.Series(np.linalg.solve(a.T @ a + np.diag(penalty), a.T @ y), index=x.columns)
        return self

    def predict_shape(self, df: pd.DataFrame) -> np.ndarray:
        return demean(self._design(df) @ self.coef, df).to_numpy()

    def _value(self, name: str, circuit: str) -> float:
        return self.coef[name] + self.coef.get(f"{circuit}|{name}", 0.0)

    def tire_cost(self, circuit: str, compound: str, age) -> np.ndarray:
        """Seconds slower than a brand-new medium, fuel excluded. Unknown circuits use the average."""
        offset = 0.0 if compound == "MEDIUM" else 10 * self._value(f"offset_{compound}", circuit)
        age = np.asarray(age, dtype=float)
        wear = self._value(f"wear_{compound}", circuit)
        if self.curved:  # backtest comparison only; it did not predict strategy better
            return offset + wear * age + self._value(f"curve_{compound}", circuit) * age ** 2 / 30
        return offset + max(wear, MIN_WEAR) * age


class TreeModel:
    """LightGBM with the rule 'older tires are never faster' built in."""

    def _x(self, df):
        return pd.DataFrame({
            "age": df["TyreLife"], "lap": df["Lap"], "track_temp": df["TrackTemp"],
            "compound": pd.Categorical(df["Compound"], categories=DRY),
            "circuit": pd.Categorical(df["Circuit"].where(df["Circuit"].isin(self.circuits)), categories=self.circuits),
        })

    def fit(self, df):
        self.circuits = sorted(df["Circuit"].unique())
        self.m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                                   monotone_constraints=[1, 0, 0, 0, 0], random_state=0, verbose=-1)
        self.m.fit(self._x(df), demean(df["LapTime"], df))
        return self

    def predict_shape(self, df):
        return demean(pd.Series(self.m.predict(self._x(df)), index=df.index), df).to_numpy()


CANDIDATES = {
    "Age only, no fuel": lambda: WearModel(fuel=False, per_circuit=False),
    "+ fuel": lambda: WearModel(per_circuit=False),
    "+ fuel, curved wear": lambda: WearModel(per_circuit=False, curved=True),
    "+ fuel, per circuit": lambda: WearModel(),
    "+ fuel, per circuit, curved wear": lambda: WearModel(curved=True),
    "LightGBM (age can only hurt)": TreeModel,
}


def shape_error(model, df: pd.DataFrame) -> float:
    return float(np.abs(demean(df["LapTime"], df).to_numpy() - model.predict_shape(df)).mean())


def forward_error(make, train: pd.DataFrame) -> float:
    """Train on past seasons, predict the next one: 2022 -> 2023, then 2022-23 -> 2024.

    Random folds would let the model learn from future races, which flatters it.
    """
    seasons = sorted(train["Season"].unique())
    return float(np.mean([shape_error(make().fit(train[train["Season"] < s]), train[train["Season"] == s])
                          for s in seasons[1:]]))


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean laps in clear air. Laps stuck behind a car hide wear, because the car ahead sets the pace."""
    clean = df[df["IsClean"] & ~(df["GapAhead"] < 1.5)]
    return (clean[clean["Season"].isin(data.TRAIN_SEASONS)],
            clean[clean["Season"] == data.TEST_SAME_RULES],
            clean[clean["Season"] == data.TEST_NEW_RULES])


def main():
    df = data.load()
    train, same, new = split(df)
    print("How strongly to average circuits together (chosen on 2022-24 only):")
    for pool in (300, 1000, 3000, 10000, 30000, 100000):
        print(f"  {pool:>6} {forward_error(lambda: WearModel(pool=pool), train):.4f}")

    scores = {}
    for name, make in CANDIDATES.items():
        m = make().fit(train)
        scores[name] = {"validation_2022_24": forward_error(make, train),
                        "test_2025": shape_error(m, same), "test_2026": shape_error(m, new)}
    print(pd.DataFrame(scores).T.round(3).to_string())

    everything = df[df["IsClean"] & df["Season"].isin(data.TRAIN_SEASONS)]
    wear = {}
    for name, laps in {"clear air only (used)": train, "including traffic": everything}.items():
        m = WearModel().fit(laps)
        wear[name] = {"laps": len(laps), **{c: m.coef[f"wear_{c}"] for c in DRY}}
    print(pd.DataFrame(wear).T.round(4).to_string())
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "model_scores.json").write_text(json.dumps({"mean_abs_error_s": scores, "wear_s_per_lap": wear}, indent=2))


if __name__ == "__main__":
    main()
