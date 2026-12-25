"""
Background metrics collector (Phase 3).

Periodically scrapes GET /metrics from every registered backend concurrently,
combines backend-side resource stats (CPU, memory, in_flight, active_workers)
with load-balancer-side rolling-window request telemetry (RPS, avg/P95 latency,
error rate, active_connections, EWMA), updates BackendRegistry.latest_metrics,
and optionally appends every snapshot row to a CSV file for offline EDA and
Phase 4-5 ML modeling.
"""

import asyncio
import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from load_balancer.registry import BackendRegistry, BackendState

logger = logging.getLogger("ilb.metrics")

CSV_COLUMNS = [
    "timestamp_iso",
    "elapsed_s",
    "backend_id",
    "capacity",
    "healthy",
    "scrape_ok",
    "scrape_latency_ms",
    "metric_age_ms",
    "cpu_percent",
    "cpu_cores",
    "memory_mb",
    "memory_percent",
    "in_flight",
    "active_workers",
    "max_workers",
    "active_connections",
    "window_requests",
    "rps",
    "avg_latency_ms",
    "p95_latency_ms",
    "ewma_latency_ms",
    "error_rate",
    "total_requests",
    "total_errors",
]


class MetricsCollector:
    """Async pull-based metrics collector with optional CSV persistence."""

    def __init__(
        self,
        registry: BackendRegistry,
        client: httpx.AsyncClient,
        interval_s: float = 0.5,
        window_s: float = 5.0,
        timeout_s: float = 1.0,
        csv_path: str | Path | None = None,
    ) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be > 0, got {interval_s}")
        if window_s <= 0:
            raise ValueError(f"window_s must be > 0, got {window_s}")

        self.registry = registry
        self.client = client
        self.interval_s = interval_s
        self.window_s = window_s
        self.timeout_s = timeout_s
        self.csv_path = Path(csv_path) if csv_path is not None else None

        self._started_at = time.monotonic()
        self._task: asyncio.Task | None = None
        self._csv_file = None
        self._csv_writer: csv.DictWriter | None = None
        self.rows_written: int = 0

    def _open_csv(self) -> None:
        if self.csv_path is None:
            return
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        self._csv_file = open(self.csv_path, mode="a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_COLUMNS)
        if not file_exists:
            self._csv_writer.writeheader()
            self._csv_file.flush()

    def _close_csv(self) -> None:
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    async def _scrape_backend(self, backend: BackendState, now_iso: str, now_mono: float) -> dict:
        t0 = time.perf_counter()
        scrape_ok = False
        scraped: dict = {}
        try:
            resp = await self.client.get(f"{backend.url}/metrics", timeout=self.timeout_s)
            if resp.status_code == 200:
                scraped = resp.json()
                self.registry.update_backend_metrics(backend.backend_id, scraped, window_s=self.window_s)
                scrape_ok = True
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Metrics scrape failed for %s: %s", backend.backend_id, exc)
        scrape_latency_ms = (time.perf_counter() - t0) * 1000.0

        wstats = backend.window_stats(window_s=self.window_s, now=now_mono)
        # If scrape failed, keep previous values marked stale via metric_age_ms
        # instead of overwriting with fake zeros!
        latest = backend.latest_metrics
        # Sample age using a fresh monotonic clock so just-updated metrics are
        # measured accurately instead of clamping against pre-scrape now_mono.
        metric_age = backend.metric_age_ms()

        return {
            "timestamp_iso": now_iso,
            "elapsed_s": round(now_mono - self._started_at, 3),
            "backend_id": backend.backend_id,
            "capacity": backend.capacity,
            "healthy": int(backend.healthy),
            "scrape_ok": int(scrape_ok),
            "scrape_latency_ms": round(scrape_latency_ms, 2),
            "metric_age_ms": metric_age,
            "cpu_percent": latest.get("cpu_percent"),
            "cpu_cores": latest.get("cpu_cores"),
            "memory_mb": latest.get("memory_mb"),
            "memory_percent": latest.get("memory_percent"),
            "in_flight": latest.get("in_flight"),
            "active_workers": latest.get("active_workers"),
            "max_workers": latest.get("max_workers"),
            "active_connections": backend.active_connections,
            "window_requests": wstats["window_requests"],
            "rps": wstats["rps"],
            "avg_latency_ms": wstats["avg_latency_ms"],
            "p95_latency_ms": wstats["p95_latency_ms"],
            "ewma_latency_ms": (
                round(backend.ewma_latency_ms, 2)
                if backend.ewma_latency_ms is not None
                else None
            ),
            "error_rate": wstats["error_rate"],
            "total_requests": backend.total_requests,
            "total_errors": backend.total_errors,
        }

    async def collect_once(self) -> list[dict]:
        """Scrape all backends once concurrently, persist rows to CSV, and return them."""
        backends = self.registry.all_backends()
        if not backends:
            return []

        now_iso = datetime.now(timezone.utc).isoformat()
        now_mono = time.monotonic()
        results = await asyncio.gather(
            *(self._scrape_backend(b, now_iso, now_mono) for b in backends),
            return_exceptions=False,
        )

        if self._csv_writer is not None and self._csv_file is not None:
            self._csv_writer.writerows(results)
            self._csv_file.flush()
            self.rows_written += len(results)

        return list(results)

    async def _run_loop(self) -> None:
        while True:
            loop_start = time.monotonic()
            await self.collect_once()
            # Keep sampling cadence roughly steady even when a scrape takes time.
            elapsed = time.monotonic() - loop_start
            sleep_s = max(0.0, self.interval_s - elapsed)
            await asyncio.sleep(sleep_s)

    def start(self) -> None:
        self._open_csv()
        self._started_at = time.monotonic()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop(), name="metrics-collector")
            logger.info(
                "MetricsCollector started (interval=%.2fs, window=%.1fs, csv=%s)",
                self.interval_s,
                self.window_s,
                self.csv_path,
            )

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._close_csv()
        logger.info("MetricsCollector stopped (rows_written=%d)", self.rows_written)
