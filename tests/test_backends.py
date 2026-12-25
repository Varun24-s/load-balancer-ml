"""
Phase 1 unit and behavior tests for the parameterized backend server.

Uses httpx.ASGITransport so tests run quickly and deterministically without
opening TCP sockets or requiring background server processes.
"""

import asyncio

import httpx

from backends.server import create_app


def _make_client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


def test_health_endpoint_metadata() -> None:
    async def run() -> None:
        app = create_app(backend_id="backend-a", capacity=1.5, max_workers=6)
        async with _make_client(app) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["backend_id"] == "backend-a"
            assert body["capacity"] == 1.5
            assert body["max_workers"] == 6
            assert body["in_flight"] == 0
            assert body["active_workers"] == 0
            assert resp.headers["X-Backend-Id"] == "backend-a"
            assert float(resp.headers["X-Queue-Wait-Ms"]) == 0.0

    asyncio.run(run())


def test_workload_endpoints_and_headers() -> None:
    async def run() -> None:
        app = create_app(backend_id="backend-b", capacity=1.0, max_workers=4)
        async with _make_client(app) as client:
            for path in ("/light", "/compute?complexity=1", "/data?size_kb=10"):
                resp = await client.get(path)
                assert resp.status_code == 200, f"{path} failed: {resp.text}"
                for header in (
                    "X-Backend-Id",
                    "X-Server-Time-Ms",
                    "X-Queue-Wait-Ms",
                    "X-Processing-Ms",
                ):
                    assert header in resp.headers, f"Missing {header} on {path}"

            data_body = (await client.get("/data?size_kb=10")).json()
            assert data_body["endpoint"] == "data"
            assert len(data_body["payload"]) == 10 * 1024

    asyncio.run(run())


def test_query_parameter_validation() -> None:
    async def run() -> None:
        app = create_app(backend_id="backend-b", capacity=1.0, max_workers=4)
        async with _make_client(app) as client:
            for bad_path in (
                "/compute?complexity=0",
                "/compute?complexity=99",
                "/data?size_kb=0",
                "/data?size_kb=999",
            ):
                resp = await client.get(bad_path)
                assert resp.status_code == 422, f"Expected 422 for {bad_path}, got {resp.status_code}"

    asyncio.run(run())


def test_capacity_scales_compute_work() -> None:
    async def run() -> None:
        fast_app = create_app(backend_id="backend-a", capacity=1.5, max_workers=6)
        slow_app = create_app(backend_id="backend-c", capacity=0.6, max_workers=2)

        async with _make_client(fast_app) as fast_c, _make_client(slow_app) as slow_c:
            fast_resp = await fast_c.get("/compute?complexity=1")
            slow_resp = await slow_c.get("/compute?complexity=1")
            assert fast_resp.status_code == 200
            assert slow_resp.status_code == 200

            fast_iters = fast_resp.json()["iterations"]
            slow_iters = slow_resp.json()["iterations"]
            # Higher capacity executes fewer simulated work units (faster response).
            assert fast_iters < slow_iters
            ratio = slow_iters / fast_iters
            assert 2.4 <= ratio <= 2.6

    asyncio.run(run())


def test_bounded_concurrency_creates_queueing_and_health_bypasses() -> None:
    async def run() -> None:
        app = create_app(backend_id="backend-c", capacity=0.6, max_workers=2)
        async with _make_client(app) as client:
            # Fire 6 /light requests at a server with only 2 worker slots.
            # At least 4 requests must wait in the queue behind the first 2.
            workload_tasks = [client.get("/light") for _ in range(6)]
            # Give the loop a tiny tick so workload tasks enter the semaphore,
            # then probe /health while the server is saturated.
            async def probe_health() -> httpx.Response:
                await asyncio.sleep(0.005)
                return await client.get("/health")

            responses = await asyncio.gather(*workload_tasks, probe_health())
            light_resps = responses[:-1]
            health_resp = responses[-1]

            assert all(r.status_code == 200 for r in light_resps)
            queue_waits = [float(r.headers["X-Queue-Wait-Ms"]) for r in light_resps]
            assert max(queue_waits) > 5.0, f"Expected queueing wait > 5 ms, got {queue_waits}"

            assert health_resp.status_code == 200
            assert float(health_resp.headers["X-Queue-Wait-Ms"]) == 0.0
            assert health_resp.json()["active_workers"] == 2
            assert health_resp.json()["in_flight"] >= 2

    asyncio.run(run())
