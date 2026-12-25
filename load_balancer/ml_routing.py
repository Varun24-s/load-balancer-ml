"""
Intelligent, uncertainty-aware, and reliability-guarded ML routing (Phase 6 & 7).

Supports four ML modes using the exact pre-dispatch feature builder from Phase 4:
  - ml_mlp         : single best MLP_curr_Huber (`models/best_mlp.pt`)
  - ml_lstm        : sequence LSTM_seq_Huber (`models/best_lstm.pt`)
  - ml_uncertainty : 5-member Deep Ensemble (`Score_i = L_hat_i + lambda * U_i`)
  - ml_adaptive    : uncertainty-aware ML with automatic fallback to LeastConnections
                     when metrics are stale, uncertainty exceeds threshold, or
                     inference exceeds budget / errors out.

Includes Phase 7 reliability features:
  - Stale metrics guard (`stale_threshold_ms`)
  - Prediction smoothing (optional EWMA over predicted scores)
  - Routing hysteresis (`hysteresis_ms`) to prevent rapid oscillation on ties
  - Inference timeout / exception fallback to LeastConnectionsStrategy
"""

import json
import logging
import time
from pathlib import Path

import torch

from load_balancer.registry import BackendState
from load_balancer.routing import LeastConnectionsStrategy, RoutingStrategy
from ml.model import LatencyLSTM, LatencyMLP, standardize_feature_dict
from monitoring.dataset_logger import build_candidate_features

logger = logging.getLogger("ilb.ml_routing")

ML_STRATEGY_MODES = frozenset({"ml_mlp", "ml_lstm", "ml_uncertainty", "ml_adaptive"})


class MLRoutingStrategy(RoutingStrategy):
    """Batched in-process PyTorch routing policy with Phase 7 reliability guards."""

    def __init__(
        self,
        mode: str = "ml_mlp",
        stats_path: str | Path = "data/processed/preprocess_stats.json",
        mlp_ckpt_path: str | Path = "models/best_mlp.pt",
        lstm_ckpt_path: str | Path = "models/best_lstm.pt",
        ensemble_ckpt_path: str | Path = "models/mlp_ensemble.pt",
        uncertainty_lambda: float = 0.5,
        stale_threshold_ms: float = 2000.0,
        max_uncertainty_ms: float = 80.0,
        inference_budget_ms: float = 10.0,
        smoothing_alpha: float = 0.6,
        hysteresis_ms: float = 3.0,
        window_s: float = 5.0,
    ) -> None:
        if mode not in ML_STRATEGY_MODES:
            raise ValueError(f"Unknown ML mode {mode!r}. Valid: {sorted(ML_STRATEGY_MODES)}")
        self.name = mode
        self.mode = mode
        self.uncertainty_lambda = uncertainty_lambda
        self.stale_threshold_ms = stale_threshold_ms
        self.max_uncertainty_ms = max_uncertainty_ms
        self.inference_budget_ms = inference_budget_ms
        self.smoothing_alpha = smoothing_alpha
        self.hysteresis_ms = hysteresis_ms
        self.window_s = window_s

        self._fallback = LeastConnectionsStrategy()
        self._smoothed_scores: dict[str, float] = {}
        self._last_selected_id: str | None = None

        # Telemetry counters for Phase 7 observability & Phase 8 ablation
        self.total_ml_decisions: int = 0
        self.total_fallbacks: int = 0
        self.fallback_reasons: dict[str, int] = {}
        self.last_inference_ms: float = 0.0
        self.last_uncertainty_ms: float = 0.0

        with open(stats_path, encoding="utf-8") as fh:
            self.stats = json.load(fh)

        self._mlp: LatencyMLP | None = None
        self._mlp_cols: list[str] = []
        self._lstm: LatencyLSTM | None = None
        self._lstm_cols: list[str] = []
        self._ensemble: list[LatencyMLP] = []
        self._ensemble_cols: list[str] = []

        if mode == "ml_mlp":
            ckpt = torch.load(mlp_ckpt_path, map_location="cpu", weights_only=False)
            self._mlp_cols = ckpt["feature_columns"]
            m = LatencyMLP(
                input_dim=ckpt["input_dim"],
                hidden_dims=tuple(ckpt["hidden_dims"]),
                dropout=ckpt.get("dropout", 0.1),
            )
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self._mlp = m

        elif mode == "ml_lstm":
            ckpt = torch.load(lstm_ckpt_path, map_location="cpu", weights_only=False)
            self._lstm_cols = ckpt["static_columns"]
            m = LatencyLSTM(
                seq_input_dim=ckpt["seq_input_dim"],
                static_input_dim=ckpt["static_input_dim"],
                hidden_dim=ckpt["hidden_dim"],
            )
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self._lstm = m

        else:  # ml_uncertainty or ml_adaptive
            ckpt = torch.load(ensemble_ckpt_path, map_location="cpu", weights_only=False)
            self._ensemble_cols = ckpt["feature_columns"]
            for sd in ckpt["state_dicts"]:
                m = LatencyMLP(
                    input_dim=ckpt["input_dim"],
                    hidden_dims=tuple(ckpt["hidden_dims"]),
                    dropout=ckpt.get("dropout", 0.1),
                )
                m.load_state_dict(sd)
                m.eval()
                self._ensemble.append(m)

    def _record_fallback(self, reason: str, candidates: list[BackendState]) -> BackendState:
        self.total_fallbacks += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        return self._fallback.select(candidates)

    def _build_lstm_tensors(
        self,
        feat_dicts: list[dict],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lag_fields = self.stats["lag_fields"]
        num_lags = self.stats["num_lags"]
        medians = self.stats["medians"]
        means = self.stats["means"]
        stds = self.stats["stds"]

        seq_batch = []
        stat_batch = []
        for fdict in feat_dicts:
            seq_steps = []
            for step_idx in range(num_lags, 0, -1):
                step_vec = []
                for field in lag_fields:
                    col = f"lag{step_idx}_{field}"
                    raw = fdict.get(col)
                    val = float(medians[col]) if raw is None else float(raw)
                    step_vec.append((val - float(means[col])) / float(stds[col]))
                seq_steps.append(step_vec)
            cur_vec = []
            for field in lag_fields:
                raw = fdict.get(field)
                val = float(medians[field]) if raw is None else float(raw)
                cur_vec.append((val - float(means[field])) / float(stds[field]))
            seq_steps.append(cur_vec)
            seq_batch.append(seq_steps)
            stat_batch.append(standardize_feature_dict(fdict, self._lstm_cols, self.stats))

        return (
            torch.tensor(seq_batch, dtype=torch.float32),
            torch.tensor(stat_batch, dtype=torch.float32),
        )

    def select(
        self,
        candidates: list[BackendState],
        req_features: dict | None = None,
    ) -> BackendState:
        if not candidates:
            raise ValueError("Cannot route: no healthy backend candidates available")
        if len(candidates) == 1:
            return candidates[0]
        if req_features is None:
            req_features = {
                "endpoint": "light",
                "is_light": 1,
                "is_compute": 0,
                "is_data": 0,
                "complexity": 0,
                "size_kb": 0,
            }

        now = time.monotonic()

        # Phase 7: Stale metrics check (adaptive / uncertainty modes fall back if any candidate is stale).
        if self.mode in {"ml_adaptive", "ml_uncertainty"}:
            for b in candidates:
                age = b.metric_age_ms(now=now)
                if age is None or age > self.stale_threshold_ms:
                    return self._record_fallback("stale_metrics", candidates)

        t0 = time.perf_counter()
        try:
            feat_dicts = [
                build_candidate_features(b, req_features, window_s=self.window_s, now=now)
                for b in candidates
            ]

            with torch.inference_mode():
                if self.mode == "ml_mlp":
                    assert self._mlp is not None
                    x = torch.tensor(
                        [standardize_feature_dict(fd, self._mlp_cols, self.stats) for fd in feat_dicts],
                        dtype=torch.float32,
                    )
                    means = self._mlp(x).tolist()
                    stds = [0.0] * len(candidates)

                elif self.mode == "ml_lstm":
                    assert self._lstm is not None
                    x_seq, x_stat = self._build_lstm_tensors(feat_dicts)
                    means = self._lstm(x_seq, x_stat).tolist()
                    stds = [0.0] * len(candidates)

                else:
                    x = torch.tensor(
                        [standardize_feature_dict(fd, self._ensemble_cols, self.stats) for fd in feat_dicts],
                        dtype=torch.float32,
                    )
                    member_preds = torch.stack([m(x) for m in self._ensemble], dim=0)
                    means = member_preds.mean(dim=0).tolist()
                    stds = member_preds.std(dim=0).tolist()

            inf_ms = (time.perf_counter() - t0) * 1000.0
            self.last_inference_ms = round(inf_ms, 4)
            mean_u = sum(stds) / len(stds)
            self.last_uncertainty_ms = round(mean_u, 2)

            if self.mode == "ml_adaptive":
                if inf_ms > self.inference_budget_ms:
                    return self._record_fallback("inference_budget_exceeded", candidates)
                if max(stds) > self.max_uncertainty_ms:
                    return self._record_fallback("high_uncertainty", candidates)

            # Score_i = L_hat_i + lambda * U_i (lambda=0 for single-model modes)
            lam = self.uncertainty_lambda if self.mode in {"ml_uncertainty", "ml_adaptive"} else 0.0
            raw_scores = [m + lam * u for m, u in zip(means, stds)]

            # Optional prediction smoothing + routing hysteresis
            final_scores: list[float] = []
            for b, raw_s in zip(candidates, raw_scores):
                if self.smoothing_alpha < 1.0 and b.backend_id in self._smoothed_scores:
                    prev = self._smoothed_scores[b.backend_id]
                    sm = self.smoothing_alpha * raw_s + (1.0 - self.smoothing_alpha) * prev
                else:
                    sm = raw_s
                self._smoothed_scores[b.backend_id] = sm
                final_scores.append(sm)

            best_idx = min(range(len(candidates)), key=lambda i: final_scores[i])
            if self.hysteresis_ms > 0.0 and self._last_selected_id is not None:
                for idx, b in enumerate(candidates):
                    if b.backend_id == self._last_selected_id:
                        if final_scores[idx] - final_scores[best_idx] < self.hysteresis_ms:
                            best_idx = idx
                        break

            chosen = candidates[best_idx]
            self._last_selected_id = chosen.backend_id
            self.total_ml_decisions += 1
            return chosen

        except Exception as exc:
            logger.warning("ML routing failed (%s), falling back to LeastConnections", exc)
            return self._record_fallback("inference_exception", candidates)

    def telemetry(self) -> dict:
        return {
            "mode": self.mode,
            "total_ml_decisions": self.total_ml_decisions,
            "total_fallbacks": self.total_fallbacks,
            "fallback_reasons": dict(self.fallback_reasons),
            "last_inference_ms": self.last_inference_ms,
            "last_uncertainty_ms": self.last_uncertainty_ms,
        }
