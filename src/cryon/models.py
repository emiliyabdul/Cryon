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


def build_model(cfg: dict, n_out: int = 5, in_ch: int = 2) -> nn.Module:
    if cfg["type"] == "cnn":
        return CausalCNN1D(in_ch, cfg["channels"], cfg["kernel"], cfg["dilations"], cfg["dropout"], n_out)
    if cfg["type"] == "lstm":
        return LSTMForecaster(in_ch, cfg["hidden"], cfg["layers"], cfg["dropout"], n_out)
    raise ValueError(f"unknown model type {cfg['type']!r}")
