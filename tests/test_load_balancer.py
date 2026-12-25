"""
Phase 2 unit and integration tests for the conventional load balancer.

Uses httpx.MockTransport and httpx.ASGITransport so tests run fast and
deterministically with zero external TCP sockets.
"""

import asyncio

import httpx

from load_balancer.health import HealthChecker
from load_balancer.proxy import create_lb_app
from load_balancer.registry import BackendRegistry
from load_balancer.routing import (
    LeastConnectionsStrategy,
    LeastResponseTimeStrategy,
    RandomStrategy,
    RoundRobinStrategy,
    create_strategy,
)


def _sample_registry(ewma_alpha: float = 0.2) -> BackendRegistry:
    reg = BackendRegistry(ewma_alpha=ewma_alpha, failure_threshold=2, recovery_threshold=2)
    reg.register("backend-a", "http://backend-a:8001", capacity=1.5)
    reg.register("backend-b", "http://backend-b:8002", capacity=1.0)
    reg.register("backend-c", "http://backend-c:8003", capacity=0.6)
    return reg


def test_round_robin_and_random_selection() -> None:
    reg = _sample_registry()
    candidates = reg.healthy_backends()

    rr = RoundRobinStrategy()
    seq = [rr.select(candidates).backend_id for _ in range(6)]
    assert seq == ["backend-a", "backend-b", "backend-c", "backend-a", "backend-b", "backend-c"]

    rnd = RandomStrategy(seed=42)
    picks = [rnd.select(candidates).backend_id for _ in range(30)]
    assert set(picks) == {"backend-a", "backend-b", "backend-c"}


def test_least_connections_tie_breaking_and_routing() -> None:
    reg = _sample_registry()
    lc = LeastConnectionsStrategy()

    # All tied at 0 connections -> rotating cursor spreads traffic evenly.
    tied_seq = [lc.select(reg.healthy_backends()).backend_id for _ in range(3)]
    assert tied_seq == ["backend-a", "backend-b", "backend-c"]

    reg.mark_request_start("backend-a")
    reg.mark_request_start("backend-a")
    reg.mark_request_start("backend-b")
    # backend-c has 0 active connections -> must be chosen next.
    assert lc.select(reg.healthy_backends()).backend_id == "backend-c"


def test_least_response_time_cold_start_and_ewma() -> None:
    reg = _sample_registry(ewma_alpha=0.5)
    lrt = LeastResponseTimeStrategy()

    # Only backend-a has a latency observation so far; unmeasured b & c must be explored first.
    reg.mark_request_start("backend-a")
    reg.mark_request_end("backend-a", latency_ms=20.0)
    first_probe = lrt.select(reg.healthy_backends()).backend_id
    assert first_probe in {"backend-b", "backend-c"}

    reg.mark_request_start("backend-b")
    reg.mark_request_end("backend-b", latency_ms=50.0)
    reg.mark_request_start("backend-c")
    reg.mark_request_end("backend-c", latency_ms=120.0)

    # Now all are measured -> picks backend-a (20 ms).
    assert lrt.select(reg.healthy_backends()).backend_id == "backend-a"

    # Simulate backend-a degrading badly; with alpha=0.5, EWMA jumps:
    # 0.5*200 + 0.5*20 = 110 ms (> 50 ms on backend-b).
    reg.mark_request_start("backend-a")
    reg.mark_request_end("backend-a", latency_ms=200.0)
    assert reg.get("backend-a").ewma_latency_ms == 110.0
    assert lrt.select(reg.healthy_backends()).backend_id == "backend-b"


def test_error_does_not_poison_ewma_or_leak_connections() -> None:
    reg = _sample_registry()
    reg.mark_request_start("backend-a")
    reg.mark_request_end("backend-a", latency_ms=40.0)

    reg.mark_request_start("backend-a")
    # Fast failure (e.g., 0.3 ms connection refused) must NOT lower EWMA.
    reg.mark_request_end("backend-a", latency_ms=0.3, is_error=True)

    state = reg.get("backend-a")
    assert state.active_connections == 0
    assert state.total_errors == 1
    assert state.ewma_latency_ms == 40.0


def test_health_checker_hysteresis_prevents_flapping_and_recovers() -> None:
    async def run() -> None:
        reg = _sample_registry()
        status_map = {"backend-a": 200, "backend-b": 200, "backend-c": 200}

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            code = status_map[host]
            return httpx.Response(code, json={"status": "ok" if code == 200 else "fail"})

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            checker = HealthChecker(registry=reg, client=client, interval_s=10.0, timeout_s=1.0)

            # Single transient failure must NOT mark backend-c unhealthy (threshold=2).
            status_map["backend-c"] = 500
            await checker.check_once()
            assert reg.get("backend-c").healthy is True
            assert reg.get("backend-c").consecutive_failures == 1

            # Second consecutive failure flips it to unhealthy.
            await checker.check_once()
            assert reg.get("backend-c").healthy is False

            # Single success is not enough to recover (recovery_threshold=2).
            status_map["backend-c"] = 200
            await checker.check_once()
            assert reg.get("backend-c").healthy is False

            # Second consecutive success restores it.
            await checker.check_once()
            assert reg.get("backend-c").healthy is True

    asyncio.run(run())


def test_proxy_forwards_request_and_tracks_headers() -> None:
    async def run() -> None:
        def upstream(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "backend": request.url.host,
                    "path": request.url.path,
                    "query": request.url.query.decode("ascii"),
                },
                headers={"X-Backend-Id": request.url.host},
            )

        lb = create_lb_app(
            backends=[
                ("backend-a", "http://backend-a:8001", 1.5),
                ("backend-b", "http://backend-b:8002", 1.0),
            ],
            strategy_name="round_robin",
            transport=httpx.MockTransport(upstream),
            enable_health_checker=False,
        )

        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                r1 = await client.get("/compute?complexity=2")
                r2 = await client.get("/light")

                assert r1.status_code == 200
                assert r1.headers["X-LB-Backend-Id"] == "backend-a"
                assert r1.headers["X-LB-Strategy"] == "round_robin"
                assert r1.headers["X-LB-Attempts"] == "1"
                assert r1.json()["query"] == "complexity=2"

                assert r2.status_code == 200
                assert r2.headers["X-LB-Backend-Id"] == "backend-b"

                # Zero leaked connections.
                for b in lb.state.registry.all_backends():
                    assert b.active_connections == 0

    asyncio.run(run())


def test_proxy_retries_and_falls_back_when_backend_fails() -> None:
    async def run() -> None:
        def upstream(request: httpx.Request) -> httpx.Response:
            if request.url.host == "backend-a":
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json={"served_by": request.url.host})

        lb = create_lb_app(
            backends=[
                ("backend-a", "http://backend-a:8001", 1.5),
                ("backend-b", "http://backend-b:8002", 1.0),
            ],
            strategy_name="round_robin",
            max_retries=1,
            transport=httpx.MockTransport(upstream),
            enable_health_checker=False,
        )

        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                resp = await client.get("/light")
                assert resp.status_code == 200
                assert resp.json()["served_by"] == "backend-b"
                assert resp.headers["X-LB-Backend-Id"] == "backend-b"
                assert resp.headers["X-LB-Attempts"] == "2"

                state_a = lb.state.registry.get("backend-a")
                state_b = lb.state.registry.get("backend-b")
                assert state_a.total_errors == 1
                assert state_a.ewma_latency_ms is None
                assert state_a.active_connections == 0
                assert state_b.active_connections == 0
                assert state_b.ewma_latency_ms is not None

    asyncio.run(run())


def test_proxy_returns_503_when_no_healthy_backends() -> None:
    async def run() -> None:
        lb = create_lb_app(
            backends=[("backend-a", "http://backend-a:8001", 1.5)],
            enable_health_checker=False,
            transport=httpx.MockTransport(lambda req: httpx.Response(200)),
        )
        lb.state.registry.get("backend-a").healthy = False

        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                resp = await client.get("/light")
                assert resp.status_code == 503

    asyncio.run(run())


def test_proxy_returns_504_on_timeout_without_leaking_connections() -> None:
    async def run() -> None:
        def timeout_upstream(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        lb = create_lb_app(
            backends=[("backend-a", "http://backend-a:8001", 1.5)],
            max_retries=0,
            transport=httpx.MockTransport(timeout_upstream),
            enable_health_checker=False,
        )

        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                resp = await client.get("/compute")
                assert resp.status_code == 504
                state_a = lb.state.registry.get("backend-a")
                assert state_a.active_connections == 0
                assert state_a.total_errors == 1

    asyncio.run(run())


def test_admin_strategy_switch_and_validation() -> None:
    async def run() -> None:
        lb = create_lb_app(
            backends=[("backend-a", "http://backend-a:8001", 1.5)],
            strategy_name="round_robin",
            transport=httpx.MockTransport(lambda req: httpx.Response(200)),
            enable_health_checker=False,
        )

        async with lb.router.lifespan_context(lb):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=lb),
                base_url="http://lb",
            ) as client:
                ok = await client.post("/lb/strategy", json={"strategy": "least_connections"})
                assert ok.status_code == 200
                assert ok.json() == {"previous": "round_robin", "strategy": "least_connections"}

                bad = await client.post("/lb/strategy", json={"strategy": "magic_ai"})
                assert bad.status_code == 400

                status = (await client.get("/lb/status")).json()
                assert status["strategy"] == "least_connections"
                assert status["total_backends"] == 1

    asyncio.run(run())


def test_create_strategy_rejects_unknown_name() -> None:
    try:
        create_strategy("nonexistent")
        raise AssertionError("Expected ValueError for unknown strategy")
    except ValueError:
        pass
