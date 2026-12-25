"""
Leak-free preprocessing and chronological dataset splitting (Phase 4).

Design guarantees:
  1. Complete workload scenarios (`periodic`, `degradation`) are held out as
     `test_unseen.csv` to measure true out-of-distribution generalization.
  2. Within each remaining scenario (`stable`, `spike`, `ramp`, `heterogeneous`),
     rows are split CHRONOLOGICALLY (70% train / 15% val / 15% test_chrono) —
     never randomly shuffled — preventing adjacent-timestamp leakage.
  3. Median imputation values and z-score (mean, std) scalers are fit ONLY on
     the training split and saved to `preprocess_stats.json` for Phase 5 & 6.
  4. Sequence tensors `[N, seq_len=5, 4]` are built directly from ordered
     historical snapshots `[lag4, lag3, lag2, lag1, current]` so Phase 5 can
     fairly compare MLP vs LSTM on identical splits.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from monitoring.dataset_logger import FEATURE_COLUMNS, LAG_FIELDS, NUM_LAGS

UNSEEN_SCENARIOS = frozenset({"periodic", "degradation"})
IGNORED_SCENARIOS = frozenset({"warmup"})
TARGET_COL = "target_latency_ms"

# Compact current-state-only feature subset (no historical lags) for ablation in Phase 5.
CURRENT_STATE_COLUMNS = [c for c in FEATURE_COLUMNS if not c.startswith("lag")]


def split_chronological_by_scenario(
    df: pd.DataFrame,
    unseen_scenarios: frozenset[str] = UNSEEN_SCENARIOS,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into (train, val, test_chrono, test_unseen).

    Preserves strict chronological order within every scenario.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1")

    train_parts, val_parts, test_parts, unseen_parts = [], [], [], []

    for scenario, grp in df.groupby("scenario", sort=True):
        if scenario in IGNORED_SCENARIOS:
            continue
        ordered = grp.sort_values("elapsed_s", kind="mergesort").reset_index(drop=True)
        if scenario in unseen_scenarios:
            unseen_parts.append(ordered)
            continue
        n = len(ordered)
        t_end = int(n * train_frac)
        v_end = int(n * (train_frac + val_frac))
        train_parts.append(ordered.iloc[:t_end])
        val_parts.append(ordered.iloc[t_end:v_end])
        test_parts.append(ordered.iloc[v_end:])

    def _cat(parts: list[pd.DataFrame]) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame(columns=df.columns)
        return pd.concat(parts, ignore_index=True)

    return _cat(train_parts), _cat(val_parts), _cat(test_parts), _cat(unseen_parts)


def fit_preprocess_stats(train_df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLUMNS) -> dict:
    """Compute leak-free imputation medians and standardization stats on TRAIN ONLY."""
    medians: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}

    for col in feature_cols:
        series = pd.to_numeric(train_df[col], errors="coerce")
        med = float(series.median()) if series.notna().any() else 0.0
        filled = series.fillna(med)
        mean = float(filled.mean())
        std = float(filled.std(ddof=0))
        if std < 1e-8:
            std = 1.0
        medians[col] = med
        means[col] = mean
        stds[col] = std

    return {
        "feature_columns": list(feature_cols),
        "current_state_columns": CURRENT_STATE_COLUMNS,
        "target_column": TARGET_COL,
        "lag_fields": list(LAG_FIELDS),
        "num_lags": NUM_LAGS,
        "unseen_scenarios": sorted(UNSEEN_SCENARIOS),
        "medians": medians,
        "means": means,
        "stds": stds,
    }


def apply_imputation(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Return a copy of df with feature NaNs filled using train-only medians."""
    out = df.copy()
    for col in stats["feature_columns"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(stats["medians"][col])
    return out


def build_sequence_tensor(df_imputed: pd.DataFrame, stats: dict) -> np.ndarray:
    """
    Build standardized sequential tensor of shape [N, NUM_LAGS + 1, len(LAG_FIELDS)].

    Time axis is ordered oldest -> newest: [lag4, lag3, lag2, lag1, current].
    """
    n = len(df_imputed)
    seq_len = stats["num_lags"] + 1
    n_fields = len(stats["lag_fields"])
    tensor = np.zeros((n, seq_len, n_fields), dtype=np.float32)

    for j, field in enumerate(stats["lag_fields"]):
        # Oldest lag first
        for step_idx, lag_k in enumerate(range(stats["num_lags"], 0, -1)):
            col = f"lag{lag_k}_{field}"
            vals = df_imputed[col].to_numpy(dtype=np.float32)
            tensor[:, step_idx, j] = (vals - stats["means"][col]) / stats["stds"][col]
        # Newest step = current pre-dispatch value
        cur_vals = df_imputed[field].to_numpy(dtype=np.float32)
        tensor[:, -1, j] = (cur_vals - stats["means"][field]) / stats["stds"][field]

    return tensor


def run_preprocessing(
    raw_csv: str | Path = "data/phase4_raw_dataset.csv",
    out_dir: str | Path = "data/processed",
) -> dict:
    raw_path = Path(raw_csv)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    total_raw = len(df)
    error_rows = int((df["is_error"] != 0).sum()) if "is_error" in df.columns else 0
    bad_status = int((df["status_code"] != 200).sum()) if "status_code" in df.columns else 0

    # Keep only valid HTTP 200 observations for latency regression.
    clean = df[(df["status_code"] == 200) & (df["is_error"] == 0)].copy()
    clean = clean[clean[TARGET_COL].notna() & (clean[TARGET_COL] > 0.0)].reset_index(drop=True)

    train_df, val_df, test_chrono_df, test_unseen_df = split_chronological_by_scenario(clean)
    if len(train_df) == 0:
        raise ValueError("Training split is empty; check raw dataset scenarios.")

    stats = fit_preprocess_stats(train_df, FEATURE_COLUMNS)

    # Save cleaned CSV splits (raw imputed units for readability & tree models)
    train_imp = apply_imputation(train_df, stats)
    val_imp = apply_imputation(val_df, stats)
    test_chrono_imp = apply_imputation(test_chrono_df, stats)
    test_unseen_imp = apply_imputation(test_unseen_df, stats)

    train_imp.to_csv(target_dir / "train.csv", index=False)
    val_imp.to_csv(target_dir / "val.csv", index=False)
    test_chrono_imp.to_csv(target_dir / "test_chrono.csv", index=False)
    test_unseen_imp.to_csv(target_dir / "test_unseen.csv", index=False)

    with open(target_dir / "preprocess_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    # Save sequence tensors for Phase 5 LSTM experiments.
    np.savez_compressed(
        target_dir / "sequence_tensors.npz",
        X_train=build_sequence_tensor(train_imp, stats),
        y_train=train_imp[TARGET_COL].to_numpy(dtype=np.float32),
        X_val=build_sequence_tensor(val_imp, stats),
        y_val=val_imp[TARGET_COL].to_numpy(dtype=np.float32),
        X_test_chrono=build_sequence_tensor(test_chrono_imp, stats),
        y_test_chrono=test_chrono_imp[TARGET_COL].to_numpy(dtype=np.float32),
        X_test_unseen=build_sequence_tensor(test_unseen_imp, stats),
        y_test_unseen=test_unseen_imp[TARGET_COL].to_numpy(dtype=np.float32),
    )

    summary = {
        "raw_rows": total_raw,
        "error_rows": error_rows,
        "non_200_rows": bad_status,
        "clean_rows": len(clean),
        "train_rows": len(train_imp),
        "val_rows": len(val_imp),
        "test_chrono_rows": len(test_chrono_imp),
        "test_unseen_rows": len(test_unseen_imp),
        "backend_distribution": clean["backend_id"].value_counts().to_dict(),
        "scenario_counts": clean["scenario"].value_counts().sort_index().to_dict(),
        "target_p50_ms": round(float(clean[TARGET_COL].median()), 1),
        "target_p95_ms": round(float(clean[TARGET_COL].quantile(0.95)), 1),
        "target_p99_ms": round(float(clean[TARGET_COL].quantile(0.99)), 1),
        "target_max_ms": round(float(clean[TARGET_COL].max()), 1),
        "raw_missing_counts": {
            col: int(clean[col].isna().sum())
            for col in FEATURE_COLUMNS
            if clean[col].isna().sum() > 0
        },
    }

    print("\n================ PHASE 4 PREPROCESSING SUMMARY ================")
    print(f"Raw rows: {summary['raw_rows']} | clean HTTP 200: {summary['clean_rows']} | errors dropped: {error_rows}")
    print(
        f"Splits -> train: {summary['train_rows']}, val: {summary['val_rows']}, "
        f"test_chrono: {summary['test_chrono_rows']}, test_unseen: {summary['test_unseen_rows']}"
    )
    print(f"Backend balance (clean): {summary['backend_distribution']}")
    print(f"Scenario counts: {summary['scenario_counts']}")
    print(
        f"Target latency (ms): p50={summary['target_p50_ms']}, p95={summary['target_p95_ms']}, "
        f"p99={summary['target_p99_ms']}, max={summary['target_max_ms']}"
    )
    print(f"Raw missingness (imputed with train medians): {summary['raw_missing_counts']}")
    print(f"Saved processed files to {target_dir}/")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Phase 4 raw dataset into leak-free splits.")
    parser.add_argument("--raw-csv", default="data/phase4_raw_dataset.csv")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()
    run_preprocessing(args.raw_csv, args.out_dir)


if __name__ == "__main__":
    main()
