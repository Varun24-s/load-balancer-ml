"""Phase 5 unit tests for shared PyTorch model architectures and standardization."""

import json
from pathlib import Path

import pandas as pd
import torch

from ml.model import LatencyLSTM, LatencyMLP, standardize_dataframe, standardize_feature_dict


def test_latency_mlp_forward_and_inference_mode() -> None:
    model = LatencyMLP(input_dim=34, hidden_dims=(64, 32), dropout=0.1)
    model.eval()
    x = torch.randn(3, 34)  # Simulates 1 batched forward pass across 3 backends
    with torch.inference_mode():
        out = model(x)
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_latency_lstm_forward_shape() -> None:
    model = LatencyLSTM(seq_input_dim=4, static_input_dim=18, hidden_dim=32, num_layers=1)
    model.eval()
    x_seq = torch.randn(5, 5, 4)
    x_static = torch.randn(5, 18)
    with torch.inference_mode():
        out = model(x_seq, x_static)
    assert out.shape == (5,)
    assert torch.isfinite(out).all()


def test_standardize_dataframe_and_dict_match() -> None:
    stats = {
        "medians": {"a": 10.0, "b": 2.0},
        "means": {"a": 10.0, "b": 4.0},
        "stds": {"a": 2.0, "b": 2.0},
    }
    cols = ["a", "b"]
    df = pd.DataFrame([{"a": None, "b": 6.0}, {"a": 14.0, "b": 2.0}])
    mat = standardize_dataframe(df, cols, stats)
    assert mat.shape == (2, 2)
    assert abs(float(mat[0, 0]) - 0.0) < 1e-6   # None -> median 10 -> (10-10)/2 = 0
    assert abs(float(mat[0, 1]) - 1.0) < 1e-6   # (6-4)/2 = 1

    vec = standardize_feature_dict({"a": None, "b": 6.0}, cols, stats)
    assert abs(vec[0] - float(mat[0, 0])) < 1e-6
    assert abs(vec[1] - float(mat[0, 1])) < 1e-6
