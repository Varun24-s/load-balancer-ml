"""
Phase 6 & 7 tests:
  - WeightedRoundRobinStrategy proportional distribution
  - MLRoutingStrategy (mlp, lstm, uncertainty, adaptive)
  - Stale metrics & inference budget fallback to LeastConnections
  - Dynamic backend registration / removal & max_concurrent_per_backend cap
"""

import asyncio
import time
from collections import Counter

import httpx

from load_balancer.ml_routing import MLRoutingStrategy
from load_balancer.proxy import create_lb_app
from load_balancer.registry import BackendRegistry
from load_balancer.routing import WeightedRoundRobinStrategy
from monitoring.dataset_logger import extract_request_features


def _populated_registry() -> BackendRegistry:
    reg = BackendRegistry()
    reg.register("backend-a", "http://backend-a:8001", capacity=1.5)
    reg.register("backend-b", "http://backend-b:8002", capacity=1.0)
    reg.register("backend-c", "http://backend-c:8003", capacity=0.6)
    for bid, cpu in (("backend-a", 15.0), ("backend-b", 35.0), ("backend-c", 70.0)):
        for _ in range(4):
            reg.update_backend_metrics(
                bid,
                {"cpu_percent": cpu, "memory_mb": 30.0, "in_flight": 1, "active_workers": 1, "max_workers": 4},
            )
    return reg


def test_weighted_round_robin_distribution() -> None:
    reg = _populated_registry()
    wrr = WeightedRoundRobinStrategy()
    picks = Counter(wrr.select(reg.healthy_backends()).backend_id for _ in range(31))
    assert picks["backend-a"] == 15
    assert picks["backend-b"] == 10
    assert picks["backend-c"] == 6


def test_ml_routing_modes_select_valid_backend() -> None:
    reg = _populated_registry()
    req_f = extract_request_features("/compute", "complexity=2")

    for mode in ("ml_mlp", "ml_lstm", "ml_uncertainty", "ml_adaptive"):
        router = MLRoutingStrategy(mode=mode)
        chosen = router.select(reg.healthy_backends(), req_features=req_f)
        assert chosen.backend_id in {"backend-a", "backend-b", "backend-c"}
        assert router.total_ml_decisions == 1
        assert router.last_inference_ms > 0.0


def test_adaptive_falls_back_on_stale_metrics() -> None:
    reg = _populated_registry()
    # Make backend-c's metrics stale (> 50 ms)
    reg.get("backend-c").latest_metrics_at = time.monotonic() - 2.0

    router = MLRoutingStrategy(mode="ml_adaptive", stale_threshold_ms=500.0)
    chosen = router.select(reg.healthy_backends())
    assert chosen.backend_id in {"backend-a", "backend-b", "backend-c"}
    assert router.total_fallbacks == 1
    assert router.fallback_reasons["stale_metrics"] == 1


def test_adaptive_falls_back_on_inference_budget_exceeded() -> None:
    reg = _populated_registry()
    router = MLRoutingStrategy(mode="ml_adaptive", inference_budget_ms=0.0)
    router.select(reg.healthy_backends())
    assert router.total_fallbacks == 1
    assert router.fallback_reasons["inference_budget_exceeded"] == 1


def test_proxy_ml_strategy_and_dynamic_backends() -> None:
    async def run() -> None:
        def upstream(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/metrics":
                return httpx.Response(200, json={"cpu_percent": 20.0, "memory_mb": 30.0, "in_flight": 0, "max_workers": 4})
            return httpx.Response(200, json={"host": request.url.host})

        lb = create_lb_app(
            backends=[
                ("backend-a", "http://backend-a:8001", 1.5),
                ("backend-b", "http://backend-b:8002", 1.0),
            ],
            strategy_name="ml_mlp",
            transport=httpx.MockTransport(upstream),
            enable_health_checker=False,
            enable_metrics_collector=False,
        )

        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                await lb.state.metrics_collector.collect_once()
                r = await client.get("/compute?complexity=2")
                assert r.status_code == 200
                assert r.headers["X-LB-Strategy"] == "ml_mlp"

                # Dynamic registration & removal
                add = await client.post(
                    "/lb/backends",
                    json={"backend_id": "backend-d", "url": "http://backend-d:8004", "capacity": 2.0},
                )
                assert add.status_code == 200
                assert lb.state.registry.get("backend-d") is not None

                rem = await client.delete("/lb/backends/backend-d")
                assert rem.status_code == 200
                assert lb.state.registry.get("backend-d") is None

                status = (await client.get("/lb/status")).json()
                assert status["ml_telemetry"]["total_ml_decisions"] >= 1

    asyncio.run(run())


def test_proxy_max_concurrent_per_backend_cap() -> None:
    async def run() -> None:
        lb = create_lb_app(
            backends=[("backend-a", "http://backend-a:8001", 1.5)],
            strategy_name="round_robin",
            max_concurrent_per_backend=1,
            transport=httpx.MockTransport(lambda req: httpx.Response(200)),
            enable_health_checker=False,
        )
        lb.state.registry.mark_request_start("backend-a")
        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                resp = await client.get("/light")
                assert resp.status_code == 503

    asyncio.run(run())
