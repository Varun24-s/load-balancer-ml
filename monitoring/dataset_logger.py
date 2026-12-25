"""
Leak-free supervised dataset logger & shared feature extractor (Phase 4 & 6).

Captures a pre-dispatch snapshot of:
  1. Request characteristics R (endpoint one-hot, complexity, size_kb)
  2. Current server state S_i (capacity, active_connections, CPU, in_flight,
     active_workers, RPS, EWMA latency, rolling avg/P95, error rate, metric age)
  3. Short historical lags H_i (last NUM_LAGS metric snapshots for backend i)

Sharing `build_candidate_features()` between offline logging (Phase 4) and
online ML inference (Phase 6) prevents training-serving skew.
"""

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs

from load_balancer.registry import BackendState

NUM_LAGS = 4
LAG_FIELDS = ("cpu_percent", "in_flight", "active_connections", "ewma_latency_ms")

LAG_COLUMNS = [
    f"lag{k}_{field}"
    for k in range(1, NUM_LAGS + 1)
    for field in LAG_FIELDS
]

FEATURE_COLUMNS = [
    # Request characteristics R
    "is_light",
    "is_compute",
    "is_data",
    "complexity",
    "size_kb",
    # Static/nominal backend capacity
    "capacity",
    "max_workers",
    # Current pre-dispatch server state S_i
    "active_connections",
    "cpu_percent",
    "memory_mb",
    "in_flight",
    "active_workers",
    "rps",
    "avg_latency_ms",
    "p95_latency_ms",
    "ewma_latency_ms",
    "error_rate",
    "metric_age_ms",
    # Short historical sequence lags H_i
    *LAG_COLUMNS,
]

DATASET_COLUMNS = [
    "timestamp_iso",
    "elapsed_s",
    "scenario",
    "strategy",
    "backend_id",
    "endpoint",
    *FEATURE_COLUMNS,
    # Outcome / target columns (STRICTLY recorded AFTER response returns)
    "status_code",
    "is_error",
    "attempts",
    "target_latency_ms",
]


def extract_request_features(path: str, query_str: str) -> dict:
    """Parse HTTP path & query string into deterministic request features R."""
    clean = path.strip("/").lower()
    params = parse_qs(query_str) if query_str else {}

    is_light = int(clean == "light")
    is_compute = int(clean == "compute")
    is_data = int(clean == "data")

    complexity = 0
    if is_compute:
        try:
            complexity = int(params.get("complexity", ["1"])[0])
        except ValueError:
            complexity = 1

    size_kb = 0
    if is_data:
        try:
            size_kb = int(params.get("size_kb", ["16"])[0])
        except ValueError:
            size_kb = 16

    endpoint = clean if clean in {"light", "compute", "data"} else "other"
    return {
        "endpoint": endpoint,
        "is_light": is_light,
        "is_compute": is_compute,
        "is_data": is_data,
        "complexity": complexity,
        "size_kb": size_kb,
    }


def build_candidate_features(
    backend: BackendState,
    req_features: dict,
    window_s: float = 5.0,
    now: float | None = None,
) -> dict:
    """
    Build one leak-free feature dict for (backend, request) at dispatch time.

    Never reads post-request timings or backend response headers.
    """
    ts_now = time.monotonic() if now is None else now
    latest = backend.latest_metrics
    wstats = backend.window_stats(window_s=window_s, now=ts_now)

    row: dict = {
        "is_light": req_features["is_light"],
        "is_compute": req_features["is_compute"],
        "is_data": req_features["is_data"],
        "complexity": req_features["complexity"],
        "size_kb": req_features["size_kb"],
        "capacity": backend.capacity,
        "max_workers": latest.get("max_workers"),
        "active_connections": backend.active_connections,
        "cpu_percent": latest.get("cpu_percent"),
        "memory_mb": latest.get("memory_mb"),
        "in_flight": latest.get("in_flight"),
        "active_workers": latest.get("active_workers"),
        "rps": wstats["rps"],
        "avg_latency_ms": wstats["avg_latency_ms"],
        "p95_latency_ms": wstats["p95_latency_ms"],
        "ewma_latency_ms": (
            round(backend.ewma_latency_ms, 2)
            if backend.ewma_latency_ms is not None
            else None
        ),
        "error_rate": wstats["error_rate"],
        "metric_age_ms": backend.metric_age_ms(now=ts_now),
    }

    # Populate lags from most recent historical snapshots (lag1 = newest snapshot,
    # lag2 = one step older, ...). Missing early history stays None.
    snaps = list(backend.recent_metric_snapshots)
    for k in range(1, NUM_LAGS + 1):
        snap = snaps[-k] if k <= len(snaps) else None
        for field in LAG_FIELDS:
            val = snap.get(field) if snap is not None else None
            if field == "ewma_latency_ms" and val is not None:
                val = round(val, 2)
            row[f"lag{k}_{field}"] = val

    return row


class DatasetLogger:
    """Append-only CSV logger for per-request supervised training examples."""

    def __init__(self, csv_path: str | Path, scenario: str = "default", window_s: float = 5.0) -> None:
        self.csv_path = Path(csv_path)
        self.scenario = scenario
        self.window_s = window_s
        self._started_at = time.monotonic()
        self._file = None
        self._writer: csv.DictWriter | None = None
        self.rows_written: int = 0

    def open(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        self._file = open(self.csv_path, mode="a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=DATASET_COLUMNS)
        if not exists:
            self._writer.writeheader()
            self._file.flush()
        self._started_at = time.monotonic()

    def close(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None

    def set_scenario(self, scenario: str) -> None:
        self.scenario = scenario

    def log_request(
        self,
        backend_id: str,
        strategy_name: str,
        req_features: dict,
        pre_dispatch_features: dict,
        status_code: int,
        is_error: bool,
        attempts: int,
        target_latency_ms: float,
    ) -> None:
        if self._writer is None or self._file is None:
            return
        if req_features["endpoint"] == "other":
            return

        now_mono = time.monotonic()
        row = {
            "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(now_mono - self._started_at, 3),
            "scenario": self.scenario,
            "strategy": strategy_name,
            "backend_id": backend_id,
            "endpoint": req_features["endpoint"],
            **pre_dispatch_features,
            "status_code": status_code,
            "is_error": int(is_error),
            "attempts": attempts,
            "target_latency_ms": round(target_latency_ms, 2),
        }
        self._writer.writerow(row)
        self.rows_written += 1
        # Periodic flush balances durability with low per-request I/O overhead.
        if self.rows_written % 20 == 0:
            self._file.flush()
