"""DeepConvLSTM (Ordonez & Roggen 2016, shallow 1-layer LSTM variant of Bock et al. 2021).

Architecture and defaults follow model/DeepConvLSTM.py and main.py of
https://github.com/mariusbock/dl-for-har (MIT licence, commit 1cbb2088b044cea9a7e0c90561f8bc592b8badc6):
2 conv blocks x 2 conv layers, 64 filters, filter width 11 along time (each sensor channel convolved
separately, Conv2d with kernel (11, 1), no padding), 1 LSTM layer with 128 units, dropout 0.5,
xavier-normal init, the label of a window is the output at the last time step.

One deliberate deviation: the reference code feeds a (batch, time, features) tensor into nn.LSTM
without batch_first=True, so the recurrence runs over the batch dimension (across windows) instead of
over time. We use batch_first=True, so each window is classified on its own. See tests and report.
"""
from __future__ import annotations

import torch
from torch import nn


class DeepConvLSTM(nn.Module):
    def __init__(self, n_channels=6, n_classes=18, window=100, n_filters=64, filter_width=11,
                 n_conv_blocks=2, lstm_units=128, drop_prob=0.5, batch_first=True):
        super().__init__()
        layers, in_f = [], 1
        for _ in range(n_conv_blocks * 2):
            layers += [nn.Conv2d(in_f, n_filters, (filter_width, 1)), nn.ReLU(inplace=True)]
            in_f = n_filters
        self.conv = nn.Sequential(*layers)
        self.seq_len = window - (filter_width - 1) * n_conv_blocks * 2
        self.n_filters, self.n_channels = n_filters, n_channels
        self.batch_first = batch_first
        self.lstm = nn.LSTM(n_filters * n_channels, lstm_units, num_layers=1, batch_first=batch_first)
        self.dropout = nn.Dropout(drop_prob)
        self.fc = nn.Linear(lstm_units, n_classes)
        self.apply(_xavier)

    def forward(self, x):                       # x: (B, T, C)
        b = x.shape[0]
        x = self.conv(x.unsqueeze(1))           # (B, F, T', C)
        x = x.permute(0, 2, 1, 3).reshape(b, self.seq_len, self.n_filters * self.n_channels)
        x, _ = self.lstm(x)                     # batch_first=False reproduces the reference quirk
        x = self.fc(self.dropout(x))            # (B, T', K)
        return x[:, -1, :]


def _xavier(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LSTM):
        for name, p in m.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(p)
            else:
                nn.init.zeros_(p)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
