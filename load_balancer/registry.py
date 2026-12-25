"""
Backend registry and per-backend runtime state.

In a single-process asyncio server, state mutations that do not yield at an
`await` execute atomically on the event-loop thread. Still, keeping every state
update inside explicit BackendRegistry methods makes invariants easy to verify
and keeps future extensions (Phase 3 metrics, Phase 6 ML features, Phase 7
dynamic registration) cleanly isolated.
"""

import time
from collections import deque
from dataclasses import dataclass, field


def _percentile(values: list[float], p: float) -> float:
    """Linearly interpolated percentile without requiring NumPy in hot paths."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


@dataclass
class BackendState:
    """Mutable runtime snapshot for a single backend instance."""

    backend_id: str
    url: str
    capacity: float = 1.0
    healthy: bool = True

    # Live traffic counters managed by the request proxy
    active_connections: int = 0
    total_requests: int = 0
    total_errors: int = 0

    # Response-time tracking (in milliseconds)
    last_latency_ms: float | None = None
    ewma_latency_ms: float | None = None

    # Health-check tracking (used by HealthChecker in Step 2.2)
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    last_health_check_at: float | None = None
    last_health_error: str | None = None

    # Phase 3: Latest backend-scraped resource metrics & staleness tracking
    latest_metrics: dict = field(default_factory=dict)
    latest_metrics_at: float | None = None

    # Phase 4: Short ring buffer of historical metric snapshots for lag/sequence features
    recent_metric_snapshots: deque = field(default_factory=lambda: deque(maxlen=10), repr=False)

    # Bounded rolling event log of (monotonic_ts, latency_ms_or_none, is_error)
    recent_events: deque = field(default_factory=lambda: deque(maxlen=2000), repr=False)

    # Bookkeeping for debugging and observability
    created_at: float = field(default_factory=time.monotonic)

    def window_stats(self, window_s: float = 5.0, now: float | None = None) -> dict:
        """Compute rolling RPS, avg/P95 latency, and error rate over the last window_s seconds."""
        if window_s <= 0:
            raise ValueError(f"window_s must be > 0, got {window_s}")
        ts_now = time.monotonic() if now is None else now
        cutoff = ts_now - window_s

        # Prune expired entries from the left (timestamps are monotonic).
        while self.recent_events and self.recent_events[0][0] < cutoff:
            self.recent_events.popleft()

        count = len(self.recent_events)
        if count == 0:
            return {
                "window_requests": 0,
                "rps": 0.0,
                "avg_latency_ms": None,
                "p95_latency_ms": None,
                "error_rate": 0.0,
            }

        errors = sum(1 for _, _, err in self.recent_events if err)
        latencies = [lat for _, lat, err in self.recent_events if (not err and lat is not None)]
        avg_lat = (sum(latencies) / len(latencies)) if latencies else None
        p95_lat = _percentile(latencies, 95.0) if latencies else None
        return {
            "window_requests": count,
            "rps": round(count / window_s, 3),
            "avg_latency_ms": round(avg_lat, 2) if avg_lat is not None else None,
            "p95_latency_ms": round(p95_lat, 2) if p95_lat is not None else None,
            "error_rate": round(errors / count, 4),
        }

    def metric_age_ms(self, now: float | None = None) -> float | None:
        """Return how stale the latest scraped backend metrics are, in milliseconds."""
        if self.latest_metrics_at is None:
            return None
        ts_now = time.monotonic() if now is None else now
        return round(max(0.0, (ts_now - self.latest_metrics_at) * 1000.0), 2)

    def to_dict(self) -> dict:
        """Return a JSON-serializable snapshot for admin/status endpoints."""
        return {
            "backend_id": self.backend_id,
            "url": self.url,
            "capacity": self.capacity,
            "healthy": self.healthy,
            "active_connections": self.active_connections,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "last_latency_ms": (
                round(self.last_latency_ms, 2) if self.last_latency_ms is not None else None
            ),
            "ewma_latency_ms": (
                round(self.ewma_latency_ms, 2) if self.ewma_latency_ms is not None else None
            ),
            "consecutive_failures": self.consecutive_failures,
            "consecutive_successes": self.consecutive_successes,
            "last_health_error": self.last_health_error,
            "metric_age_ms": self.metric_age_ms(),
            "latest_metrics": self.latest_metrics,
        }


class BackendRegistry:
    """
    Central source of truth for the backend pool.

    Stores registered backends, exposes healthy candidates to routing policies,
    and updates live counters as requests start, finish, or fail.
    """

    def __init__(
        self,
        ewma_alpha: float = 0.2,
        failure_threshold: int = 2,
        recovery_threshold: int = 2,
    ) -> None:
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError(f"ewma_alpha must be in (0, 1], got {ewma_alpha}")
        if failure_threshold < 1 or recovery_threshold < 1:
            raise ValueError("failure_threshold and recovery_threshold must be >= 1")

        self.ewma_alpha = ewma_alpha
        self.failure_threshold = failure_threshold
        self.recovery_threshold = recovery_threshold
        self._backends: dict[str, BackendState] = {}

    def register(self, backend_id: str, url: str, capacity: float = 1.0) -> BackendState:
        """Register a backend (normalizing trailing slashes on its base URL)."""
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        normalized_url = url.rstrip("/")
        state = BackendState(
            backend_id=backend_id,
            url=normalized_url,
            capacity=capacity,
        )
        self._backends[backend_id] = state
        return state

    def unregister(self, backend_id: str) -> BackendState | None:
        """Remove a backend from the pool if present."""
        return self._backends.pop(backend_id, None)

    def get(self, backend_id: str) -> BackendState | None:
        return self._backends.get(backend_id)

    def all_backends(self) -> list[BackendState]:
        """Return all registered backends in registration order."""
        return list(self._backends.values())

    def healthy_backends(self, exclude: set[str] | None = None) -> list[BackendState]:
        """Return healthy backends, optionally excluding IDs already tried on retry."""
        excluded = exclude or set()
        return [
            b for b in self._backends.values()
            if b.healthy and b.backend_id not in excluded
        ]

    # --- Proxy lifecycle accounting ---

    def mark_request_start(self, backend_id: str) -> None:
        state = self._backends[backend_id]
        state.active_connections += 1
        state.total_requests += 1

    def mark_request_end(
        self,
        backend_id: str,
        latency_ms: float | None,
        is_error: bool = False,
    ) -> None:
        """
        Decrement in-flight count and record latency/error stats.

        Latency is only folded into EWMA on successful responses so fast
        connection-refused failures (e.g., 0.3 ms) don't trick Least Response
        Time into preferring a broken backend!
        """
        state = self._backends[backend_id]
        state.active_connections = max(0, state.active_connections - 1)
        now = time.monotonic()
        if is_error:
            state.total_errors += 1
            state.recent_events.append((now, None, True))
            return
        if latency_ms is not None and latency_ms >= 0.0:
            state.last_latency_ms = latency_ms
            state.recent_events.append((now, latency_ms, False))
            if state.ewma_latency_ms is None:
                state.ewma_latency_ms = latency_ms
            else:
                a = self.ewma_alpha
                state.ewma_latency_ms = a * latency_ms + (1.0 - a) * state.ewma_latency_ms

    def update_backend_metrics(self, backend_id: str, metrics: dict, window_s: float = 5.0) -> None:
        """Store the latest scraped backend resource metrics and append to history buffer."""
        state = self._backends[backend_id]
        now = time.monotonic()
        state.latest_metrics = metrics
        state.latest_metrics_at = now
        wstats = state.window_stats(window_s=window_s, now=now)
        state.recent_metric_snapshots.append({
            "ts": now,
            "cpu_percent": metrics.get("cpu_percent"),
            "memory_mb": metrics.get("memory_mb"),
            "in_flight": metrics.get("in_flight"),
            "active_workers": metrics.get("active_workers"),
            "max_workers": metrics.get("max_workers"),
            "active_connections": state.active_connections,
            "rps": wstats["rps"],
            "ewma_latency_ms": state.ewma_latency_ms,
            "error_rate": wstats["error_rate"],
        })

    # --- Health-check accounting with hysteresis ---

    def record_health_result(
        self,
        backend_id: str,
        ok: bool,
        error: str | None = None,
    ) -> bool:
        """
        Record one health probe result and return True if health state flipped.

        Using consecutive failure/recovery thresholds prevents flapping when a
        single probe times out during a brief CPU/GIL spike (as seen in Phase 1).
        """
        state = self._backends[backend_id]
        state.last_health_check_at = time.monotonic()
        was_healthy = state.healthy

        if ok:
            state.consecutive_failures = 0
            state.consecutive_successes += 1
            state.last_health_error = None
            if not state.healthy and state.consecutive_successes >= self.recovery_threshold:
                state.healthy = True
        else:
            state.consecutive_successes = 0
            state.consecutive_failures += 1
            state.last_health_error = error
            if state.healthy and state.consecutive_failures >= self.failure_threshold:
                state.healthy = False

        return state.healthy != was_healthy

    def reset_stats(self) -> None:
        """Reset cumulative counters and latency estimates (never touches active_connections)."""
        for state in self._backends.values():
            state.total_requests = 0
            state.total_errors = 0
            state.last_latency_ms = None
            state.ewma_latency_ms = None
            state.recent_events.clear()

    def snapshot(self) -> list[dict]:
        """Return a JSON-serializable list of all backend states."""
        return [b.to_dict() for b in self._backends.values()]
