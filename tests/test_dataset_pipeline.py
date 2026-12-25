"""
Phase 4 unit and integration tests:
  - backend /admin/capacity degradation & recovery hook
  - leak-free pre-dispatch feature extraction (including historical lags)
  - chronological splitting & held-out unseen scenarios
  - train-only median imputation and sequence tensor shapes
"""

import asyncio
import csv
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from backends.server import create_app
from load_balancer.proxy import create_lb_app
from load_balancer.registry import BackendRegistry
from ml.preprocess import (
    UNSEEN_SCENARIOS,
    apply_imputation,
    build_sequence_tensor,
    fit_preprocess_stats,
    run_preprocessing,
    split_chronological_by_scenario,
)
from monitoring.dataset_logger import (
    DATASET_COLUMNS,
    FEATURE_COLUMNS,
    LAG_FIELDS,
    NUM_LAGS,
    build_candidate_features,
    extract_request_features,
)


def test_backend_admin_capacity_degrade_and_recover() -> None:
    async def run() -> None:
        app = create_app(backend_id="backend-a", capacity=1.5, max_workers=6)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_deg = await client.post("/admin/capacity", json={"capacity": 0.4, "extra_delay_ms": 10.0})
            assert r_deg.status_code == 200
            body = r_deg.json()
            assert body["capacity"] == 0.4
            assert body["initial_capacity"] == 1.5
            assert body["extra_delay_ms"] == 10.0

            # Omitting capacity resets back to initial_capacity
            r_rec = await client.post("/admin/capacity", json={})
            assert r_rec.status_code == 200
            assert r_rec.json()["capacity"] == 1.5
            assert r_rec.json()["extra_delay_ms"] == 0.0

    asyncio.run(run())


def test_request_and_pre_dispatch_features_with_lags() -> None:
    req_f = extract_request_features("/compute", "complexity=3")
    assert req_f["endpoint"] == "compute"
    assert req_f["is_compute"] == 1
    assert req_f["is_light"] == 0
    assert req_f["complexity"] == 3
    assert req_f["size_kb"] == 0

    reg = BackendRegistry()
    state = reg.register("backend-a", "http://backend-a:8001", capacity=1.5)
    # Push 2 historical snapshots
    reg.update_backend_metrics("backend-a", {"cpu_percent": 15.0, "in_flight": 1, "active_workers": 1, "max_workers": 6})
    reg.update_backend_metrics("backend-a", {"cpu_percent": 45.0, "in_flight": 3, "active_workers": 3, "max_workers": 6})

    feats = build_candidate_features(state, req_f)
    assert feats["capacity"] == 1.5
    assert feats["lag1_cpu_percent"] == 45.0
    assert feats["lag2_cpu_percent"] == 15.0
    assert feats["lag3_cpu_percent"] is None
    assert feats["lag4_cpu_percent"] is None
    # Strictly no post-hoc leakage columns
    for forbidden in ("server_ms", "queue_ms", "proc_ms", "target_latency_ms"):
        assert forbidden not in feats


def test_proxy_logs_dataset_rows_without_leakage(tmp_path: Path) -> None:
    async def run() -> None:
        csv_file = tmp_path / "ds.csv"

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/metrics":
                return httpx.Response(200, json={"cpu_percent": 22.0, "memory_mb": 40.0, "in_flight": 1, "max_workers": 4})
            return httpx.Response(200, json={"ok": True})

        lb = create_lb_app(
            backends=[("backend-a", "http://backend-a:8001", 1.5)],
            transport=httpx.MockTransport(handler),
            enable_health_checker=False,
            enable_metrics_collector=False,
            dataset_csv_path=str(csv_file),
            dataset_scenario="stable",
        )
        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                await lb.state.metrics_collector.collect_once()
                await client.get("/data?size_kb=32")
                await client.post("/lb/scenario", json={"scenario": "spike"})
                await client.get("/light")

        with open(csv_file, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == DATASET_COLUMNS
            rows = list(reader)
            assert len(rows) == 2
            assert rows[0]["scenario"] == "stable"
            assert rows[0]["endpoint"] == "data"
            assert rows[0]["size_kb"] == "32"
            assert rows[1]["scenario"] == "spike"
            assert rows[1]["endpoint"] == "light"
            assert float(rows[0]["target_latency_ms"]) >= 0.0

    asyncio.run(run())


def test_chronological_split_unseen_isolation_and_sequence_tensors(tmp_path: Path) -> None:
    rows = []
    for scenario in ("warmup", "stable", "spike", "periodic"):
        for i in range(20):
            row = {
                "timestamp_iso": "2026-01-01T00:00:00+00:00",
                "elapsed_s": float(i),
                "scenario": scenario,
                "strategy": "round_robin",
                "backend_id": "backend-a",
                "endpoint": "light",
                "status_code": 200,
                "is_error": 0,
                "attempts": 1,
                "target_latency_ms": 10.0 + i,
            }
            for col in FEATURE_COLUMNS:
                row[col] = np.nan if (col == "cpu_percent" and i == 0) else float(i + 1)
            rows.append(row)

    raw_csv = tmp_path / "raw.csv"
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    out_dir = tmp_path / "processed"
    summary = run_preprocessing(raw_csv=raw_csv, out_dir=out_dir)

    # Warmup excluded; periodic held out strictly in test_unseen.
    assert summary["train_rows"] == 28       # 14 from stable + 14 from spike
    assert summary["val_rows"] == 6          # 3 + 3
    assert summary["test_chrono_rows"] == 6  # 3 + 3
    assert summary["test_unseen_rows"] == 20 # all periodic

    train_df = pd.read_csv(out_dir / "train.csv")
    val_df = pd.read_csv(out_dir / "val.csv")
    assert set(train_df["scenario"]).isdisjoint(UNSEEN_SCENARIOS)
    assert "warmup" not in set(train_df["scenario"])
    assert train_df["cpu_percent"].isna().sum() == 0

    # Chronological order strictly preserved within scenario
    st_train = train_df[train_df["scenario"] == "stable"]["elapsed_s"]
    st_val = val_df[val_df["scenario"] == "stable"]["elapsed_s"]
    assert st_train.max() < st_val.min()

    # Sequence tensor shape matches [N, NUM_LAGS + 1, len(LAG_FIELDS)]
    npz = np.load(out_dir / "sequence_tensors.npz")
    assert npz["X_train"].shape == (28, NUM_LAGS + 1, len(LAG_FIELDS))
    assert npz["X_test_unseen"].shape == (20, NUM_LAGS + 1, len(LAG_FIELDS))
    assert not np.isnan(npz["X_train"]).any()
