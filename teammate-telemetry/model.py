"""Step 2: the network, and a way to see which parts of the lap it looks at."""
import torch
from torch import nn


class TelemetryCNN(nn.Module):
    """Slides small pattern detectors along the lap, then averages what they found.

    Input: (laps, 5 channels, 500 points). Output: one score per driver.
    Small on purpose: a few thousand laps cannot support a big network without it memorising them.
    """

    def __init__(self, channels: int = 5, classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def saliency(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """How much each point of each lap moved the decision, shape (laps, 500).

    The gradient of (driver 1 score - driver 0 score) with respect to the input: a large value means
    a small change in the telemetry there would have changed the answer.
    """
    model.eval()
    x = x.clone().requires_grad_(True)
    out = model(x)
    (out[:, 1] - out[:, 0]).sum().backward()
    return x.grad.abs().sum(dim=1)
