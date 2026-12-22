"""Two simpler models the GRU must beat."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES, to_tensors
from model import masked_softmax


def position_only(t: dict, sharpness: float) -> np.ndarray:
    """No learning at all: chances fall off with position, e.g. leader 2.7x more likely than P2 at sharpness 1."""
    position = t["X"][..., 0]  # FEATURES[0] is position
    return masked_softmax(-sharpness * position, t["active"])


def fit_sharpness(t: dict, scores) -> float:
    """Pick the sharpness with the best score on the given races."""
    return min((0.25, 0.5, 1.0, 1.5, 2.0, 3.0), key=lambda k: scores(position_only(t, k), t)["log_loss"])


class LightGBMWin:
    """Each driver-lap is a row; the label is "did this driver win the race?".

    The model's raw score per row goes through masked_softmax per lap, so chances add up to 100%.
    It sees one lap at a time, with no memory of earlier laps beyond what the features carry.
    """

    def fit(self, train: pd.DataFrame) -> "LightGBMWin":
        self.m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                                    subsample=0.8, subsample_freq=1, random_state=0, verbose=-1)
        self.m.fit(train[FEATURES], train["Winner"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Win chances shaped like to_tensors(df): (races, laps, drivers)."""
        scored = df.assign(score=self.m.predict(df[FEATURES], raw_score=True))
        t = to_tensors(scored, ["score"])
        return masked_softmax(t["X"][..., 0], t["active"])
