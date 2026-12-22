"""Step 4: train both models, score them on races they never saw, and draw the results.

    uv run python train.py
    uv run python train.py --replay "2026 British Grand Prix"

Races are split by date, never by lap: 2022-24 train, early 2025 picks settings,
late 2025 (same car rules) and 2026 (new car rules) are the tests.
"""
import argparse
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

import data
from baseline import LightGBMWin, fit_sharpness, position_only
from data import ROOT
from features import FEATURES, add_features, to_tensors
from model import WinGRU, masked_softmax, win_loss

TRAIN_SEASONS = (2022, 2023, 2024)
MID_2025 = "2025-07-01"
EPOCHS = 150
PATIENCE = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    season, date = df["Season"], df["Date"]
    parts = {
        "train": df[season.isin(TRAIN_SEASONS)],
        "validation": df[(season == 2025) & (date < MID_2025)],
        "test_2025": df[(season == 2025) & (date >= MID_2025)],
        "test_2026": df[season == 2026],
    }
    return {k: v for k, v in parts.items() if len(v)}


def score(probs: np.ndarray, t: dict) -> dict:
    """Log loss, Brier score and accuracy over every lap where the eventual winner was running."""
    races = np.arange(len(t["winner"]))
    p_win = probs[races, :, t["winner"]]  # (races, laps)
    valid = t["active"][races, :, t["winner"]]
    truth = np.zeros_like(probs)
    truth[races, :, t["winner"]] = 1
    brier = (((probs - truth) ** 2) * t["active"]).sum(axis=-1)
    picked = probs.argmax(axis=-1) == t["winner"][:, None]
    progress = np.broadcast_to(np.arange(probs.shape[1])[None] + 1, valid.shape) / valid.sum(axis=1, keepdims=True)
    early = valid & (progress <= 0.5)
    return {
        "log_loss": float(-np.log(np.clip(p_win[valid], 1e-15, 1)).mean()),
        "brier": float(brier[valid].mean()),
        "accuracy": float(picked[valid].mean()),
        "accuracy_first_half": float(picked[early].mean()) if early.any() else None,
        "laps": int(valid.sum()),
        "races": len(races),
    }


def standardise(x: np.ndarray, active: np.ndarray, mean=None, std=None):
    """Scale features with training-race statistics only; inactive slots stay 0."""
    if mean is None:
        mean, std = x[active].mean(axis=0), x[active].std(axis=0) + 1e-6
    return np.where(active[..., None], (x - mean) / std, 0).astype(np.float32), mean, std


def fit_gru(train: dict, val: dict, seed: int = 0, epochs: int = EPOCHS) -> WinGRU:
    """Train with early stopping on validation log loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = WinGRU(train["X"].shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    tensors = {k: torch.from_numpy(train[k]).to(DEVICE) for k in ("X", "active", "winner")}
    best, best_state, waited = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for batch in np.array_split(rng.permutation(len(train["winner"])), max(1, len(train["winner"]) // 8)):
            opt.zero_grad()
            loss = win_loss(model(tensors["X"][batch]), tensors["active"][batch], tensors["winner"][batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        current = score(predict_gru(model, val), val)["log_loss"]
        if current < best:
            best, best_state, waited = current, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_gru(model: WinGRU, t: dict) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    x, active = torch.from_numpy(t["X"]).to(device), torch.from_numpy(t["active"]).to(device)
    return masked_softmax(model(x), active).cpu().numpy()


def calibration_chart(probs: np.ndarray, t: dict) -> go.Figure:
    """Do drivers given a 30% chance win about 30% of the time?"""
    races = np.arange(len(t["winner"]))
    truth = np.zeros_like(probs, bool)
    truth[races, :, t["winner"]] = True
    p, won = probs[t["active"]], truth[t["active"]]
    edges = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
    which = np.digitize(p, edges) - 1
    rows = [(p[which == b].mean(), won[which == b].mean(), (which == b).sum()) for b in range(len(edges) - 1)
            if (which == b).any()]
    said, happened, n = map(np.array, zip(*rows))
    fig = go.Figure([
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#c2c2c2", dash="dot"), name="Perfect",
                   hoverinfo="skip"),
        go.Scatter(x=said, y=happened, mode="lines+markers", line=dict(color=COLORS[0], width=2), marker=dict(size=8),
                   name="GRU", customdata=n, hovertemplate="said %{x:.0%}, won %{y:.0%} (%{customdata} driver-laps)"),
    ])
    fig.update_layout(template="plotly_white", width=600, height=600, xaxis_title="Predicted chance of winning",
                      yaxis_title="How often they won", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    return fig


def replay_chart(probs: np.ndarray, t: dict, race: str, laps: pd.DataFrame) -> go.Figure:
    """Win chance per lap for every driver who ever passed 10%, with safety car laps shaded."""
    i = t["race"].index(race)
    p, active = probs[i], t["active"][i]
    last = int(active.any(axis=1).nonzero()[0].max()) + 1
    shown = [d for d in np.argsort(-p.max(axis=0)) if p[:, d].max() > 0.1][:len(COLORS)]
    fig = go.Figure()
    sc = laps[(laps["RaceId"] == race) & (laps["safety_car"] + laps["virtual_safety_car"] > 0)]["Lap"].unique()
    for lap in sc:
        fig.add_vrect(x0=lap - 0.5, x1=lap + 0.5, fillcolor="#e7e7e7", line_width=0, layer="below")
    for color, d in zip(COLORS, shown):
        fig.add_scatter(x=np.arange(1, last + 1), y=np.where(active[:last, d], p[:last, d], np.nan),
                        name=t["drivers"][i][d], line=dict(color=color, width=2),
                        hovertemplate="%{y:.0%}")
    winner = t["drivers"][i][t["winner"][i]]
    fig.update_layout(template="plotly_white", width=900, height=500, hovermode="x unified",
                      title=f"{race}: chance of winning after each lap (winner: {winner}; grey = safety car)",
                      xaxis_title="Lap", yaxis_title="Chance of winning", yaxis_tickformat=".0%")
    return fig


def main(replay: str | None = None, seeds: int = 3):
    laps = add_features(data.load())
    parts = split(laps)
    tensors = {k: to_tensors(v) for k, v in parts.items()}
    scaled = {}
    mean = std = None
    for k, t in tensors.items():  # train comes first, so its statistics are used for every split
        x, mean, std = standardise(t["X"], t["active"], mean, std)
        scaled[k] = dict(t, X=x)
    sizes = ", ".join(f"{k} {len(t['race'])}" for k, t in tensors.items())
    print(f"Races: {sizes}; device {DEVICE}")

    sharp = fit_sharpness(tensors["validation"], score)
    lgbm = LightGBMWin().fit(parts["train"])
    # Several seeds: with about 100 races, one lucky run proves little. Keep the best on validation.
    grus = [fit_gru(scaled["train"], scaled["validation"], seed) for seed in range(seeds)]
    gru = min(grus, key=lambda m: score(predict_gru(m, scaled["validation"]), scaled["validation"])["log_loss"])

    results = {}
    for name in [k for k in tensors if k != "train"]:
        t = tensors[name]
        results[name] = {
            f"Position only (sharpness {sharp})": score(position_only(t, sharp), t),
            "LightGBM": score(lgbm.predict(parts[name]), t),
            "GRU": score(predict_gru(gru, scaled[name]), scaled[name]),
        }
        print(f"\n{name}\n" + pd.DataFrame(results[name]).T.round(3).to_string())

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "scores.json").write_text(json.dumps(results, indent=2))
    torch.save({"state": gru.state_dict(), "mean": mean, "std": std, "features": FEATURES}, out / "gru.pt")
    last = [k for k in tensors if k.startswith("test")][-1]
    probs = predict_gru(gru, scaled[last])
    calibration_chart(probs, tensors[last]).write_html(out / "calibration.html")
    race = replay or tensors[last]["race"][0]
    for k, t in tensors.items():
        if race in t["race"]:
            replay_chart(predict_gru(gru, scaled[k]), t, race, parts[k]).write_html(out / "replay.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", help='race to draw, e.g. "2026 British Grand Prix" (default: first test race)')
    main(p.parse_args().replay)
