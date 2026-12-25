"""
Train a 5-member Deep Ensemble of MLP_curr_Huber models (Phase 6).

Each ensemble member is trained on the identical train/val split with a
different random seed. At inference time:
  - Predicted latency  = mean({L_hat^(m)})
  - Epistemic uncertainty U_i = std({L_hat^(m)})

Saves checkpoint to `models/mlp_ensemble.pt`.

Usage:
    python -m ml.train_ensemble
"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader, TensorDataset

from ml.model import LatencyMLP, standardize_dataframe

DATA_DIR = Path("data/processed")
OUT_PATH = Path("models/mlp_ensemble.pt")
SEEDS = [42, 101, 202, 303, 404]


def train_single_member(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    max_epochs: int = 150,
    patience: int = 20,
) -> tuple[dict, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=64,
        shuffle=True,
    )
    model = LatencyMLP(input_dim=X_tr.shape[1], hidden_dims=(64, 32), dropout=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=25.0)

    best_state = copy.deepcopy(model.state_dict())
    best_val_mae = float("inf")
    stale = 0

    for _ in range(max_epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_preds = model(torch.from_numpy(X_va)).numpy()
        val_mae = float(mean_absolute_error(y_va, val_preds))
        if val_mae < best_val_mae - 1e-3:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    return best_state, round(best_val_mae, 2)


def main() -> None:
    with open(DATA_DIR / "preprocess_stats.json", encoding="utf-8") as fh:
        stats = json.load(fh)

    cols = stats["current_state_columns"]
    target_col = stats["target_column"]

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    chrono_df = pd.read_csv(DATA_DIR / "test_chrono.csv")
    unseen_df = pd.read_csv(DATA_DIR / "test_unseen.csv")

    X_tr = standardize_dataframe(train_df, cols, stats)
    y_tr = train_df[target_col].to_numpy(dtype=np.float32)
    X_va = standardize_dataframe(val_df, cols, stats)
    y_va = val_df[target_col].to_numpy(dtype=np.float32)
    X_ch = standardize_dataframe(chrono_df, cols, stats)
    y_ch = chrono_df[target_col].to_numpy(dtype=np.float32)
    X_un = standardize_dataframe(unseen_df, cols, stats)
    y_un = unseen_df[target_col].to_numpy(dtype=np.float32)

    t0 = time.perf_counter()
    member_states = []
    member_val_maes = []
    models = []

    for seed in SEEDS:
        state_dict, val_mae = train_single_member(X_tr, y_tr, X_va, y_va, seed=seed)
        member_states.append(state_dict)
        member_val_maes.append(val_mae)
        m = LatencyMLP(input_dim=len(cols), hidden_dims=(64, 32), dropout=0.1)
        m.load_state_dict(state_dict)
        m.eval()
        models.append(m)

    # Evaluate ensemble mean & uncertainty
    with torch.inference_mode():
        ch_preds = torch.stack([m(torch.from_numpy(X_ch)) for m in models], dim=0).numpy()
        un_preds = torch.stack([m(torch.from_numpy(X_un)) for m in models], dim=0).numpy()

    ch_mean, ch_std = ch_preds.mean(axis=0), ch_preds.std(axis=0)
    un_mean, un_std = un_preds.mean(axis=0), un_preds.std(axis=0)

    chrono_mae = float(mean_absolute_error(y_ch, ch_mean))
    unseen_mae = float(mean_absolute_error(y_un, un_mean))
    train_s = round(time.perf_counter() - t0, 2)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seeds": SEEDS,
            "state_dicts": member_states,
            "input_dim": len(cols),
            "feature_columns": cols,
            "hidden_dims": [64, 32],
            "dropout": 0.1,
            "member_val_maes": member_val_maes,
            "ensemble_chrono_mae": round(chrono_mae, 2),
            "ensemble_unseen_mae": round(unseen_mae, 2),
        },
        OUT_PATH,
    )

    print(f"Trained {len(SEEDS)}-member Deep Ensemble in {train_s}s -> {OUT_PATH}")
    print(f"Member val MAEs: {member_val_maes}")
    print(f"Ensemble chrono MAE={chrono_mae:.2f} ms (mean uncertainty U={ch_std.mean():.2f} ms)")
    print(f"Ensemble unseen MAE={unseen_mae:.2f} ms (mean uncertainty U={un_std.mean():.2f} ms)")


if __name__ == "__main__":
    main()
