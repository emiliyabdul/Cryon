"""The two fixed architectures (plan step 7)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalCNN1D(nn.Module):
    """Stacked dilated causal convolutions; the last position feeds a linear head."""

    def __init__(self, in_ch=2, channels=64, kernel=3, dilations=(1, 2, 4, 8), dropout=0.1, n_out=5):
        super().__init__()
        self.kernel, self.dilations = kernel, tuple(dilations)
        chans = [in_ch] + [channels] * len(self.dilations)
        self.convs = nn.ModuleList(
            nn.Conv1d(chans[i], chans[i + 1], kernel, dilation=d) for i, d in enumerate(self.dilations)
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(channels, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, W, C)
        h = x.transpose(1, 2)
        for conv, d in zip(self.convs, self.dilations):
            h = self.drop(F.gelu(conv(F.pad(h, ((self.kernel - 1) * d, 0)))))  # left pad = causal
        return self.head(h[:, :, -1])


class LSTMForecaster(nn.Module):
    def __init__(self, in_ch=2, hidden=64, layers=2, dropout=0.1, n_out=5):
        super().__init__()
        self.lstm = nn.LSTM(in_ch, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class ResidualOnMean(nn.Module):
    """Extra experiment (not in the plan): forecast = mean of the last k inputs + learned correction.

    The mean of the last k values is the best baseline on the LiCSAR data. The inner
    network's head starts at zero, so an untrained model equals that baseline and
    training only learns what the mean misses.
    """

    def __init__(self, inner: nn.Module, k: int):
        super().__init__()
        self.inner, self.k = inner, int(k)
        nn.init.zeros_(inner.head.weight)
        nn.init.zeros_(inner.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x[:, -self.k:, 0].mean(dim=1, keepdim=True)  # inputs are relative to the last value, like y
        return base + self.inner(x)


def build_model(cfg: dict, n_out: int = 5, in_ch: int | None = None) -> nn.Module:
    if in_ch is None:
        in_ch = 3 if cfg.get("spatial") else 2  # spatial models also read the neighbour channel Xn
    if cfg["type"] == "cnn":
        net = CausalCNN1D(in_ch, cfg["channels"], cfg["kernel"], cfg["dilations"], cfg["dropout"], n_out)
    elif cfg["type"] == "lstm":
        net = LSTMForecaster(in_ch, cfg["hidden"], cfg["layers"], cfg["dropout"], n_out)
    else:
        raise ValueError(f"unknown model type {cfg['type']!r}")
    k = cfg.get("residual_k")
    if k is None:
        return net
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"residual_k must be resolved to a positive int before building, got {k!r}")
    return ResidualOnMean(net, k)
