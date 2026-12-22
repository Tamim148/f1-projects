"""Step 3: the GRU, and how any model's scores become win chances that add up to 100%."""
import numpy as np
import torch
from torch import nn


def masked_softmax(scores, active):
    """Turn scores into probabilities across the drivers still running on each lap.

    Works on numpy arrays or torch tensors; the last axis is drivers. Retired drivers get exactly 0,
    and a lap with nobody running is all 0.
    """
    if isinstance(scores, np.ndarray):
        s = np.where(active, scores, -np.inf)
        top = np.max(s, axis=-1, keepdims=True)
        e = np.where(active, np.exp(s - np.where(np.isfinite(top), top, 0)), 0.0)
        total = e.sum(axis=-1, keepdims=True)
        return np.divide(e, total, out=np.zeros_like(e), where=total > 0)
    probs = torch.softmax(scores.masked_fill(~active, float("-inf")), dim=-1)
    return torch.nan_to_num(probs, nan=0.0)


class WinGRU(nn.Module):
    """Reads each driver's race lap by lap and keeps a short memory of what happened.

    The same small network is used for every driver (it learns "what does a winning race look like",
    not who the driver is). Its score per lap goes through masked_softmax across the field.
    Input (races, laps, drivers, features) -> scores (races, laps, drivers).
    """

    def __init__(self, features: int, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        races, laps, drivers, feats = x.shape
        per_driver = x.permute(0, 2, 1, 3).reshape(races * drivers, laps, feats)
        out, _ = self.gru(per_driver)  # one direction only, so lap t never sees lap t+1
        return self.head(out).reshape(races, drivers, laps).permute(0, 2, 1)


def win_loss(scores: torch.Tensor, active: torch.Tensor, winner: torch.Tensor) -> torch.Tensor:
    """Average over every lap of -log(chance given to the real winner)."""
    # -1e9, not -inf: a lap with no one running would otherwise turn the gradients into NaN.
    log_p = torch.log_softmax(scores.masked_fill(~active, -1e9), dim=-1)
    races = torch.arange(len(winner), device=scores.device)
    picked = log_p[races, :, winner]  # (races, laps)
    valid = active[races, :, winner]  # laps where the eventual winner was running
    return -(picked[valid]).mean()
