"""
Shared PyTorch model architectures and feature standardization helpers (Phase 5 & 6).

Keeping LatencyMLP and LatencyLSTM in a single importable module ensures that
models trained in Phase 5 notebooks can be loaded directly by the Phase 6
reverse proxy with zero architecture drift or training-serving skew.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def standardize_dataframe(
    df: pd.DataFrame,
    feature_cols: list[str],
    stats: dict,
) -> np.ndarray:
    """
    Impute with train-only medians and apply train-only z-score scaling.

    Returns a float32 NumPy array of shape [N, len(feature_cols)].
    """
    medians = stats["medians"]
    means = stats["means"]
    stds = stats["stds"]

    cols = []
    for col in feature_cols:
        arr = pd.to_numeric(df[col], errors="coerce").fillna(medians[col]).to_numpy(dtype=np.float32)
        arr = (arr - float(means[col])) / float(stds[col])
        cols.append(arr)
    return np.column_stack(cols).astype(np.float32)


def standardize_feature_dict(
    features: dict,
    feature_cols: list[str],
    stats: dict,
) -> list[float]:
    """Standardize a single pre-dispatch feature dict for online LB inference."""
    medians = stats["medians"]
    means = stats["means"]
    stds = stats["stds"]

    vec: list[float] = []
    for col in feature_cols:
        raw = features.get(col)
        val = float(medians[col]) if raw is None else float(raw)
        vec.append((val - float(means[col])) / float(stds[col]))
    return vec


class LatencyMLP(nn.Module):
    """Feed-forward neural network for request latency regression."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout

        layers: list[nn.Module] = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LatencyLSTM(nn.Module):
    """
    Sequence + static context model for request latency regression.

    Processes historical server metric sequences `[B, seq_len, seq_input_dim]`
    with an LSTM, concatenates the final hidden state with current/request
    context `[B, static_input_dim]`, and predicts expected latency (ms).
    """

    def __init__(
        self,
        seq_input_dim: int,
        static_input_dim: int,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_input_dim = seq_input_dim
        self.static_input_dim = static_input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=seq_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_input_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x_seq)
        last_hidden = h_n[-1]
        combined = torch.cat([last_hidden, x_static], dim=-1)
        return self.head(combined).squeeze(-1)
