"""
Phase 1: Parameterized FastAPI backend server.

We launch this single module multiple times on different TCP ports and with
different simulated capacities to form a heterogeneous backend pool:
  - /health   : fast liveness check (bypasses the workload worker pool)
  - /light    : low-latency I/O-style endpoint (cache hit / simple read)
  - /compute  : CPU-bound endpoint executed in a worker thread
  - /data     : medium I/O + JSON payload endpoint (DB/disk style fetch)

Each workload endpoint acquires a slot from a bounded worker semaphore so
queueing delay emerges naturally when concurrency exceeds server capacity.
"""

import argparse
import asyncio
import logging
import random
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import uvicorn
import psutil
from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

# Baseline workload constants calibrated for capacity=1.0
LIGHT_BASE_DELAY_S = 0.012          # ~12 ms simulated fast read
DATA_BASE_DELAY_S = 0.035           # ~35 ms base DB/disk latency
DATA_PER_KB_DELAY_S = 0.0005        # +0.5 ms per KB of payload
COMPUTE_BASE_ITERATIONS = 600_000   # ~80 ms on a typical laptop core


def _run_cpu_work(iterations: int) -> int:
    """Pure, deterministic CPU-bound loop (safe to run in a worker thread)."""
    return sum((i * i) % 97 for i in range(iterations))


class CapacityUpdateRequest(BaseModel):
    capacity: float | None = Field(default=None, gt=0.0, description="New capacity multiplier (>0); omit to reset.")
    extra_delay_ms: float = Field(default=0.0, ge=0.0, description="Optional injected per-request delay (ms).")


def create_app(backend_id: str, capacity: float, max_workers: int) -> FastAPI:
    """Create and configure a FastAPI backend instance."""
    logger = logging.getLogger(backend_id)

    app = FastAPI(
        title=f"ILB Backend ({backend_id})",
        description="Simulated backend server for the Intelligent Load Balancer project.",
    )

    # Store per-instance state on app.state (no module-level mutable globals).
    app.state.backend_id = backend_id
    app.state.initial_capacity = capacity
    app.state.capacity = capacity
    app.state.extra_delay_ms = 0.0
    app.state.max_workers = max_workers
    app.state.started_at = time.monotonic()
    app.state.in_flight = 0        # Total workload requests (queued + executing)
    app.state.active_workers = 0   # Requests currently holding a worker slot
    app.state.semaphore = asyncio.Semaphore(max_workers)
    app.state.rng = random.Random()
    # Non-blocking process monitor. Prime cpu_percent once so the very first
    # /metrics scrape reports CPU usage since startup rather than always 0.0.
    app.state.process = psutil.Process()
    app.state.process.cpu_percent(interval=None)
    app.state.cpu_count = psutil.cpu_count() or 1
    app.state.last_cpu_percent = 0.0
    app.state.last_metrics_sample_at = time.monotonic()

    @asynccontextmanager
    async def acquire_worker(request: Request):
        """
        Track queueing wait time separately from actual execution time.

        Single-threaded asyncio only switches tasks at `await`, so updating
        these counters on the event-loop thread has no race conditions.
        """
        app.state.in_flight += 1
        queue_start = time.perf_counter()
        try:
            async with app.state.semaphore:
                queue_wait_ms = (time.perf_counter() - queue_start) * 1000.0
                app.state.active_workers += 1
                proc_start = time.perf_counter()
                try:
                    yield queue_wait_ms
                finally:
                    proc_ms = (time.perf_counter() - proc_start) * 1000.0
                    app.state.active_workers -= 1
                    request.state.queue_wait_ms = queue_wait_ms
                    request.state.processing_ms = proc_ms
        finally:
            app.state.in_flight -= 1

    def jittered(value: float, spread: float = 0.10) -> float:
        """Apply bounded multiplicative jitter (e.g., +/-10%) for realistic variance."""
        factor = 1.0 + app.state.rng.uniform(-spread, spread)
        return max(0.0, value * factor)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Measure server-side total time for every incoming HTTP request."""
        start = time.perf_counter()
        response = await call_next(request)
        total_ms = (time.perf_counter() - start) * 1000.0

        queue_ms = getattr(request.state, "queue_wait_ms", 0.0)
        proc_ms = getattr(request.state, "processing_ms", total_ms)

        logger.info(
            "method=%s path=%s status=%d total_ms=%.2f queue_ms=%.2f proc_ms=%.2f in_flight=%d",
            request.method,
            request.url.path,
            response.status_code,
            total_ms,
            queue_ms,
            proc_ms,
            app.state.in_flight,
        )
        response.headers["X-Backend-Id"] = app.state.backend_id
        response.headers["X-Server-Time-Ms"] = f"{total_ms:.2f}"
        response.headers["X-Queue-Wait-Ms"] = f"{queue_ms:.2f}"
        response.headers["X-Processing-Ms"] = f"{proc_ms:.2f}"
        return response

    @app.get("/health")
    async def health() -> dict:
        """Liveness endpoint. Intentionally bypasses the workload semaphore."""
        uptime_s = time.monotonic() - app.state.started_at
        return {
            "status": "ok",
            "backend_id": app.state.backend_id,
            "capacity": app.state.capacity,
            "max_workers": app.state.max_workers,
            "in_flight": app.state.in_flight,
            "active_workers": app.state.active_workers,
            "uptime_seconds": round(uptime_s, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/metrics")
    async def metrics() -> dict:
        """
        Lightweight Prometheus-style pull metrics endpoint.

        Uses interval=None on psutil so reading CPU% never blocks the event loop.
        If two scrapes arrive almost instantaneously (< 50 ms apart), reuses the
        last CPU sample to avoid noisy divide-by-near-zero spikes.
        """
        now = time.monotonic()
        if (now - app.state.last_metrics_sample_at) >= 0.05:
            app.state.last_cpu_percent = app.state.process.cpu_percent(interval=None)
            app.state.last_metrics_sample_at = now

        mem_info = app.state.process.memory_info()
        return {
            "backend_id": app.state.backend_id,
            "capacity": app.state.capacity,
            "cpu_percent": round(app.state.last_cpu_percent, 2),
            "cpu_cores": app.state.cpu_count,
            "memory_mb": round(mem_info.rss / (1024.0 * 1024.0), 2),
            "memory_percent": round(app.state.process.memory_percent(), 2),
            "in_flight": app.state.in_flight,
            "active_workers": app.state.active_workers,
            "max_workers": app.state.max_workers,
            "uptime_seconds": round(now - app.state.started_at, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @app.post("/admin/capacity")
    async def update_capacity(payload: CapacityUpdateRequest) -> dict:
        """
        Controlled chaos/degradation hook for Phase 4 & 7 experiments.

        Allows dynamically throttling or restoring a backend's effective
        processing capacity (and/or adding fixed delay) without restarting it.
        """
        new_cap = app.state.initial_capacity if payload.capacity is None else payload.capacity
        app.state.capacity = new_cap
        app.state.extra_delay_ms = payload.extra_delay_ms
        logger.warning(
            "Updated backend capacity=%s (initial=%s), extra_delay_ms=%.1f",
            app.state.capacity,
            app.state.initial_capacity,
            app.state.extra_delay_ms,
        )
        return {
            "backend_id": app.state.backend_id,
            "capacity": app.state.capacity,
            "initial_capacity": app.state.initial_capacity,
            "extra_delay_ms": app.state.extra_delay_ms,
        }

    @app.get("/light")
    async def light(request: Request) -> dict:
        """Fast I/O-bound endpoint (e.g., cache hit or lightweight metadata read)."""
        async with acquire_worker(request) as queue_wait_ms:
            delay_s = jittered(LIGHT_BASE_DELAY_S / app.state.capacity) + (app.state.extra_delay_ms / 1000.0)
            await asyncio.sleep(delay_s)
        return {
            "endpoint": "light",
            "backend_id": app.state.backend_id,
            "capacity": app.state.capacity,
            "queue_wait_ms": round(queue_wait_ms, 2),
            "simulated_io_ms": round(delay_s * 1000.0, 2),
        }

    @app.get("/compute")
    async def compute(
        request: Request,
        complexity: int = Query(default=1, ge=1, le=5, description="Relative CPU work factor"),
    ) -> dict:
        """CPU-bound endpoint offloaded to a worker thread to keep /health responsive."""
        iterations = max(1, int((COMPUTE_BASE_ITERATIONS * complexity) / app.state.capacity))
        async with acquire_worker(request) as queue_wait_ms:
            if app.state.extra_delay_ms > 0.0:
                await asyncio.sleep(app.state.extra_delay_ms / 1000.0)
            checksum = await asyncio.to_thread(_run_cpu_work, iterations)
        return {
            "endpoint": "compute",
            "backend_id": app.state.backend_id,
            "capacity": app.state.capacity,
            "complexity": complexity,
            "iterations": iterations,
            "checksum": checksum,
            "queue_wait_ms": round(queue_wait_ms, 2),
        }

    @app.get("/data")
    async def data(
        request: Request,
        size_kb: int = Query(default=16, ge=1, le=256, description="Approximate payload size in KB"),
    ) -> dict:
        """Mixed I/O + serialization endpoint returning a variable-sized JSON payload."""
        async with acquire_worker(request) as queue_wait_ms:
            base_s = DATA_BASE_DELAY_S + (DATA_PER_KB_DELAY_S * size_kb)
            delay_s = jittered(base_s / app.state.capacity) + (app.state.extra_delay_ms / 1000.0)
            await asyncio.sleep(delay_s)
            # Build a simple deterministic payload of roughly size_kb kilobytes.
            payload = "x" * (size_kb * 1024)
        return {
            "endpoint": "data",
            "backend_id": app.state.backend_id,
            "capacity": app.state.capacity,
            "size_kb": size_kb,
            "queue_wait_ms": round(queue_wait_ms, 2),
            "simulated_io_ms": round(delay_s * 1000.0, 2),
            "payload": payload,
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single ILB backend server.")
    parser.add_argument("--id", required=True, dest="backend_id", help="Unique name, e.g. backend-a")
    parser.add_argument("--port", type=int, required=True, help="TCP port to listen on, e.g. 8001")
    parser.add_argument(
        "--capacity",
        type=float,
        default=1.0,
        help="Relative processing capacity multiplier (> 0). Higher = faster.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max concurrent workload requests before queueing (default: round(4 * capacity), min 1).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.capacity <= 0:
        raise ValueError(f"--capacity must be > 0, got {args.capacity}")

    max_workers = args.max_workers
    if max_workers is None:
        max_workers = max(1, round(4 * args.capacity))
    if max_workers < 1:
        raise ValueError(f"--max-workers must be >= 1, got {max_workers}")

    print(
        f"[STARTUP] Starting {args.backend_id} on http://{args.host}:{args.port} "
        f"(capacity={args.capacity}, max_workers={max_workers})"
    )
    app = create_app(
        backend_id=args.backend_id,
        capacity=args.capacity,
        max_workers=max_workers,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
