"""
Phase 3 unit and integration tests for backend /metrics, rolling window stats,
and MetricsCollector CSV persistence + stale-metric handling.
"""

import asyncio
import csv
import time
from pathlib import Path

import httpx

from backends.server import create_app
from load_balancer.proxy import create_lb_app
from load_balancer.registry import BackendRegistry
from monitoring.collector import CSV_COLUMNS, MetricsCollector


def test_backend_metrics_endpoint() -> None:
    async def run() -> None:
        app = create_app(backend_id="backend-a", capacity=1.5, max_workers=6)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/metrics")
            assert resp.status_code == 200
            data = resp.json()
            assert data["backend_id"] == "backend-a"
            assert data["capacity"] == 1.5
            assert data["max_workers"] == 6
            assert data["cpu_cores"] >= 1
            assert data["memory_mb"] > 0.0
            assert data["in_flight"] == 0
            assert data["active_workers"] == 0

    asyncio.run(run())


def test_registry_window_stats_and_expiry() -> None:
    reg = BackendRegistry()
    state = reg.register("backend-b", "http://backend-b:8002", capacity=1.0)

    t0 = time.monotonic()
    # One old event that should expire outside a 5s window.
    state.recent_events.append((t0 - 10.0, 999.0, False))
    # Four recent events: 3 successes (10, 20, 100 ms) + 1 error.
    state.recent_events.append((t0 - 2.0, 10.0, False))
    state.recent_events.append((t0 - 1.5, 20.0, False))
    state.recent_events.append((t0 - 1.0, 100.0, False))
    state.recent_events.append((t0 - 0.5, None, True))

    stats = state.window_stats(window_s=5.0, now=t0)
    assert stats["window_requests"] == 4
    assert stats["rps"] == 0.8
    assert stats["error_rate"] == 0.25
    assert stats["avg_latency_ms"] == round((10.0 + 20.0 + 100.0) / 3.0, 2)
    assert stats["p95_latency_ms"] > 80.0


def test_metrics_collector_writes_csv_and_handles_scrape_failure(tmp_path: Path) -> None:
    async def run() -> None:
        reg = BackendRegistry()
        reg.register("backend-a", "http://backend-a:8001", capacity=1.5)
        reg.register("backend-b", "http://backend-b:8002", capacity=1.0)

        fail_b = False

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "backend-b" and fail_b:
                raise httpx.ConnectError("down", request=request)
            return httpx.Response(
                200,
                json={
                    "backend_id": request.url.host,
                    "capacity": 1.5 if request.url.host == "backend-a" else 1.0,
                    "cpu_percent": 42.5,
                    "cpu_cores": 8,
                    "memory_mb": 55.0,
                    "memory_percent": 0.4,
                    "in_flight": 2,
                    "active_workers": 2,
                    "max_workers": 4,
                },
            )

        csv_file = tmp_path / "metrics.csv"
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            collector = MetricsCollector(
                registry=reg,
                client=client,
                interval_s=0.5,
                window_s=5.0,
                csv_path=csv_file,
            )
            collector._open_csv()
            try:
                rows_ok = await collector.collect_once()
                assert len(rows_ok) == 2
                assert all(r["scrape_ok"] == 1 for r in rows_ok)
                assert rows_ok[0]["cpu_percent"] == 42.5

                # Wait briefly and fail backend-b scrape -> preserve stale values & age grows.
                await asyncio.sleep(0.05)
                fail_b = True
                rows_fail = await collector.collect_once()
                row_b = next(r for r in rows_fail if r["backend_id"] == "backend-b")
                assert row_b["scrape_ok"] == 0
                assert row_b["cpu_percent"] == 42.5  # preserved stale metric, NOT zeroed
                assert row_b["metric_age_ms"] >= 40.0
            finally:
                collector._close_csv()

        assert csv_file.exists()
        with open(csv_file, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == CSV_COLUMNS
            all_rows = list(reader)
            assert len(all_rows) == 4

    asyncio.run(run())


def test_proxy_lb_metrics_endpoint() -> None:
    async def run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/metrics":
                return httpx.Response(200, json={"cpu_percent": 10.0, "memory_mb": 40.0, "in_flight": 0})
            return httpx.Response(200, json={"ok": True})

        lb = create_lb_app(
            backends=[("backend-a", "http://backend-a:8001", 1.5)],
            transport=httpx.MockTransport(handler),
            enable_health_checker=False,
            enable_metrics_collector=False,
        )
        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                await client.get("/light")
                await lb.state.metrics_collector.collect_once()
                resp = await client.get("/lb/metrics")
                assert resp.status_code == 200
                data = resp.json()
                assert len(data["backends"]) == 1
                b = data["backends"][0]
                assert b["backend_metrics"]["cpu_percent"] == 10.0
                assert b["window"]["window_requests"] == 1

    asyncio.run(run())
