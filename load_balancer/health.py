"""
Background asynchronous health checker.

Periodically probes GET /health on every registered backend concurrently and
updates BackendRegistry using consecutive failure/recovery thresholds so that
brief CPU/GIL spikes (observed in Phase 1) do not cause health-check flapping.
"""

import asyncio
import logging

import httpx

from load_balancer.registry import BackendRegistry, BackendState

logger = logging.getLogger("ilb.health")


class HealthChecker:
    """Runs periodic /health probes for all registered backends."""

    def __init__(
        self,
        registry: BackendRegistry,
        client: httpx.AsyncClient,
        interval_s: float = 2.0,
        timeout_s: float = 1.0,
    ) -> None:
        self.registry = registry
        self.client = client
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self._task: asyncio.Task | None = None

    async def _probe_backend(self, backend: BackendState) -> bool:
        """Send one /health probe and return True if the backend's state flipped."""
        url = f"{backend.url}/health"
        try:
            resp = await self.client.get(url, timeout=self.timeout_s)
            ok = resp.status_code == 200
            err = None if ok else f"HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"

        flipped = self.registry.record_health_result(backend.backend_id, ok=ok, error=err)
        if flipped:
            new_status = "HEALTHY" if backend.healthy else "UNHEALTHY"
            logger.warning(
                "backend=%s transitioned -> %s (err=%s)",
                backend.backend_id,
                new_status,
                err,
            )
        return flipped

    async def check_once(self) -> None:
        """Probe all registered backends concurrently once."""
        backends = self.registry.all_backends()
        if not backends:
            return
        # return_exceptions=True ensures one unexpected bug cannot stop the loop.
        await asyncio.gather(
            *(self._probe_backend(b) for b in backends),
            return_exceptions=True,
        )

    async def _run_loop(self) -> None:
        while True:
            await self.check_once()
            await asyncio.sleep(self.interval_s)

    def start(self) -> None:
        """Start the background health-check task if not already running."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop(), name="health-checker")
            logger.info(
                "HealthChecker started (interval=%.2fs, timeout=%.2fs)",
                self.interval_s,
                self.timeout_s,
            )

    async def stop(self) -> None:
        """Cancel and await the background health-check task cleanly."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        logger.info("HealthChecker stopped")
