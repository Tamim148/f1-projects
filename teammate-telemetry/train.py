"""Step 3: train the network, compare it with simple baselines, and draw where it looks.

    uv run python train.py

Laps are split by whole session: practice sessions train the model, qualifying sessions test it.
Laps from one session are never on both sides, because laps from the same session look alike
(same weather, same rubber on the track) and would make the test far too easy.
"""
import json

import numpy as np
import plotly.graph_objects as go
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from torch import nn

import data
from data import ROOT
from model import TelemetryCNN, saliency

EPOCHS = 60
PATIENCE = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def split(d: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(train, validation, test) lap indices. Test = qualifying; validation = a fifth of practice sessions."""
    quali = np.char.find(d["session_id"], "Qualifying") >= 0
    quali |= np.char.find(d["session_id"], "Shootout") >= 0
    practice = np.unique(d["session_id"][~quali])
    rng = np.random.default_rng(seed)
    val_sessions = rng.choice(practice, max(1, len(practice) // 5), replace=False)
    val = np.isin(d["session_id"], val_sessions)
    return np.flatnonzero(~quali & ~val), np.flatnonzero(val), np.flatnonzero(quali)


def standardise(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Scale each channel with training-lap statistics only, so the test set leaks nothing."""
    mean = x[train].mean(axis=(0, 2), keepdims=True)
    std = x[train].std(axis=(0, 2), keepdims=True) + 1e-6
    return ((x - mean) / std).astype(np.float32)


def fit(x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray, seed: int = 0,
        epochs: int = EPOCHS) -> TelemetryCNN:
    """Train with early stopping: keep the version that did best on validation laps."""
    torch.manual_seed(seed)
    model = TelemetryCNN(channels=x.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    # Weight each driver equally even if one has more laps.
    counts = np.bincount(y[train], minlength=2)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(train) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE))
    xt, yt = torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    best, best_state, waited = -1.0, None, 0
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        for batch in np.array_split(rng.permutation(train), max(1, len(train) // 64)):
            opt.zero_grad()
            loss_fn(model(xt[batch]), yt[batch]).backward()
            opt.step()
        score = balanced_accuracy_score(y[val], predict(model, x[val]))
        if score > best:
            best, best_state, waited = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model: TelemetryCNN, x: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.from_numpy(x).to(DEVICE)).argmax(dim=1).cpu().numpy()


def baselines(d: dict, x: np.ndarray, train: np.ndarray, test: np.ndarray) -> dict:
    """Simple models the CNN must beat to be worth it."""
    y = d["y"]
    flat = x[:, :, ::10].reshape(len(x), -1)  # every 10th point: 250 numbers per lap
    # Lap time relative to the session's best: if this alone works, "style" may just be "who is faster".
    best = {s: d["lap_time"][d["session_id"] == s].min() for s in np.unique(d["session_id"])}
    pace = (d["lap_time"] / np.array([best[s] for s in d["session_id"]]))[:, None]
    out = {"always the more common driver": balanced_accuracy_score(y[test], np.full(len(test), np.bincount(y[train]).argmax()))}
    for name, feats in {"logistic regression on lap time": pace, "logistic regression on raw telemetry": flat}.items():
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(feats[train], y[train])
        out[name] = balanced_accuracy_score(y[test], m.predict(feats[test]))
    return out


def saliency_map(model: TelemetryCNN, d: dict, x: np.ndarray, test: np.ndarray) -> go.Figure:
    """Track map of the best-covered test event, coloured by how much each part decided the answer."""
    events, counts = np.unique(d["event"][test], return_counts=True)
    event = events[counts.argmax()]
    laps = test[d["event"][test] == event]
    weight = saliency(model, torch.from_numpy(x[laps]).to(DEVICE)).mean(dim=0).cpu().numpy()
    track = d["xy"][laps].mean(axis=0)
    fig = go.Figure(go.Scatter(
        x=track[0], y=track[1], mode="markers",
        marker=dict(color=weight, colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]], size=7,
                    colorbar=dict(title="Influence")),
        hovertemplate="%{marker.color:.3f}<extra></extra>"))
    fig.update_layout(title=f"Where the network tells {' and '.join(d['drivers'])} apart: {event} qualifying",
                      template="plotly_white", width=800, height=700)
    fig.update_yaxes(scaleanchor="x", visible=False)
    fig.update_xaxes(visible=False)
    return fig


def main(seeds: int = 5):
    d = data.load()
    data.check(d)
    train, val, test = split(d)
    x = standardise(d["X"], train)
    y = d["y"]
    print(f"{len(train)} train / {len(val)} validation / {len(test)} test laps on {DEVICE}")
    scores = baselines(d, x, train, test)
    # Several seeds, because with a few hundred test laps one lucky run proves little.
    runs = []
    for seed in range(seeds):
        model = fit(x, y, train, val, seed)
        runs.append(balanced_accuracy_score(y[test], predict(model, x[test])))
    scores["1D CNN"] = float(np.mean(runs))
    scores["1D CNN, spread across seeds"] = [float(min(runs)), float(max(runs))]
    for k, v in scores.items():
        print(f"  {k:<40} {v if isinstance(v, list) else round(v, 3)}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "scores.json").write_text(json.dumps(
        {"drivers": d["drivers"].tolist(), "laps": {"train": len(train), "validation": len(val), "test": len(test)},
         "balanced_accuracy": scores}, indent=2, default=float))
    torch.save(model.state_dict(), ROOT / "results" / "cnn.pt")
    saliency_map(model, d, x, test).write_html(ROOT / "results" / "saliency_map.html")


if __name__ == "__main__":
    main()
