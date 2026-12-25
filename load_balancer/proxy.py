"""
Asynchronous FastAPI reverse proxy load balancer.

Lifecycle:
  1. At startup (FastAPI lifespan), creates ONE shared httpx.AsyncClient pool
     for HTTP keep-alive reuse and starts the background HealthChecker.
  2. For each incoming request, picks a healthy backend using the active
     RoutingStrategy, tracks active_connections with guaranteed cleanup in
     `finally`, forwards the request asynchronously, and retries on another
     healthy backend if a transport error occurs.
  3. Exposes /lb/* admin endpoints for observability and runtime policy swaps.
"""

import argparse
import logging
import time
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from load_balancer.health import HealthChecker
from load_balancer.ml_routing import ML_STRATEGY_MODES, MLRoutingStrategy
from load_balancer.registry import BackendRegistry
from load_balancer.routing import STRATEGY_FACTORIES, RoutingStrategy, create_strategy
from monitoring.collector import MetricsCollector
from monitoring.dataset_logger import (
    DatasetLogger,
    build_candidate_features,
    extract_request_features,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ilb.proxy")

# RFC 9110 hop-by-hop headers must not be forwarded across a reverse proxy.
HOP_BY_HOP_REQUEST_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})

# httpx decodes chunked/compressed bodies, so forwarding upstream encoding or
# length headers verbatim can corrupt the response seen by the client.
HOP_BY_HOP_RESPONSE_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-encoding",
    "content-length",
})

IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE"})

DEFAULT_BACKENDS = [
    ("backend-a", "http://127.0.0.1:8001", 1.5),
    ("backend-b", "http://127.0.0.1:8002", 1.0),
    ("backend-c", "http://127.0.0.1:8003", 0.6),
]


class StrategyUpdateRequest(BaseModel):
    strategy: str


class ScenarioUpdateRequest(BaseModel):
    scenario: str


class RegisterBackendRequest(BaseModel):
    backend_id: str
    url: str
    capacity: float = 1.0


ALL_STRATEGIES = sorted(set(STRATEGY_FACTORIES) | set(ML_STRATEGY_MODES))


def build_strategy(name: str, window_s: float = 5.0) -> RoutingStrategy:
    """Create either a conventional or ML-based routing strategy."""
    key = name.strip().lower()
    if key in ML_STRATEGY_MODES:
        return MLRoutingStrategy(mode=key, window_s=window_s)
    return create_strategy(key)


def _filter_headers(headers, excluded: frozenset[str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in excluded}


def create_lb_app(
    backends: list[tuple[str, str, float]] | None = None,
    strategy_name: str = "round_robin",
    health_interval_s: float = 2.0,
    health_timeout_s: float = 1.0,
    request_timeout_s: float = 10.0,
    max_retries: int = 1,
    ewma_alpha: float = 0.2,
    failure_threshold: int = 2,
    recovery_threshold: int = 2,
    transport: httpx.AsyncBaseTransport | None = None,
    enable_health_checker: bool = True,
    enable_metrics_collector: bool = False,
    metrics_interval_s: float = 0.5,
    metrics_window_s: float = 5.0,
    metrics_csv_path: str | None = None,
    dataset_csv_path: str | None = None,
    dataset_scenario: str = "default",
    max_concurrent_per_backend: int | None = None,
) -> FastAPI:
    """Create and configure the asynchronous load balancer FastAPI app."""
    registry = BackendRegistry(
        ewma_alpha=ewma_alpha,
        failure_threshold=failure_threshold,
        recovery_threshold=recovery_threshold,
    )
    for backend_id, url, capacity in (backends or DEFAULT_BACKENDS):
        registry.register(backend_id=backend_id, url=url, capacity=capacity)

    strategy = build_strategy(strategy_name, window_s=metrics_window_s)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout_s),
            limits=limits,
            transport=transport,
        )
        health_checker = HealthChecker(
            registry=registry,
            client=client,
            interval_s=health_interval_s,
            timeout_s=health_timeout_s,
        )
        metrics_collector = MetricsCollector(
            registry=registry,
            client=client,
            interval_s=metrics_interval_s,
            window_s=metrics_window_s,
            timeout_s=health_timeout_s,
            csv_path=metrics_csv_path,
        )
        dataset_logger = (
            DatasetLogger(
                csv_path=dataset_csv_path,
                scenario=dataset_scenario,
                window_s=metrics_window_s,
            )
            if dataset_csv_path is not None
            else None
        )
        app.state.client = client
        app.state.health_checker = health_checker
        app.state.metrics_collector = metrics_collector
        app.state.dataset_logger = dataset_logger

        if enable_health_checker:
            health_checker.start()
        if enable_metrics_collector:
            metrics_collector.start()
        if dataset_logger is not None:
            dataset_logger.open()
        try:
            yield
        finally:
            if dataset_logger is not None:
                dataset_logger.close()
            if enable_metrics_collector:
                await metrics_collector.stop()
            if enable_health_checker:
                await health_checker.stop()
            await client.aclose()

    app = FastAPI(
        title="Intelligent ML-Based Load Balancer (Phase 2)",
        description="Asynchronous FastAPI reverse proxy with conventional routing policies.",
        lifespan=lifespan,
    )
    app.state.registry = registry
    app.state.strategy = strategy
    app.state.max_retries = max_retries
    app.state.request_timeout_s = request_timeout_s
    app.state.max_concurrent_per_backend = max_concurrent_per_backend

    # --- Admin & observability endpoints (registered before catch-all proxy) ---

    @app.get("/lb/health")
    async def lb_health() -> dict:
        healthy_count = len(registry.healthy_backends())
        total_count = len(registry.all_backends())
        return {
            "status": "ok" if healthy_count > 0 else "degraded",
            "strategy": app.state.strategy.name,
            "healthy_backends": healthy_count,
            "total_backends": total_count,
        }

    @app.get("/lb/status")
    async def lb_status() -> dict:
        backends_snapshot = registry.snapshot()
        ml_telemetry = (
            app.state.strategy.telemetry()
            if isinstance(app.state.strategy, MLRoutingStrategy)
            else None
        )
        return {
            "strategy": app.state.strategy.name,
            "available_strategies": ALL_STRATEGIES,
            "healthy_backends": sum(1 for b in backends_snapshot if b["healthy"]),
            "total_backends": len(backends_snapshot),
            "ml_telemetry": ml_telemetry,
            "backends": backends_snapshot,
        }

    @app.post("/lb/strategy")
    async def set_strategy(payload: StrategyUpdateRequest) -> dict:
        try:
            new_strategy = build_strategy(payload.strategy, window_s=metrics_window_s)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        old_name = app.state.strategy.name
        app.state.strategy = new_strategy
        logger.info("Switched routing strategy: %s -> %s", old_name, new_strategy.name)
        return {"previous": old_name, "strategy": new_strategy.name}

    @app.post("/lb/backends")
    async def register_backend(payload: RegisterBackendRequest) -> dict:
        """Dynamically register or update a backend server at runtime (Phase 7)."""
        try:
            state = registry.register(
                backend_id=payload.backend_id,
                url=payload.url,
                capacity=payload.capacity,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        logger.info("Registered backend %s at %s (capacity=%s)", state.backend_id, state.url, state.capacity)
        return {"status": "registered", "backend": state.to_dict()}

    @app.delete("/lb/backends/{backend_id}")
    async def unregister_backend(backend_id: str) -> dict:
        """Dynamically remove a backend server from the pool (Phase 7)."""
        removed = registry.unregister(backend_id)
        if removed is None:
            raise HTTPException(status_code=404, detail=f"Backend {backend_id!r} not found")
        logger.info("Unregistered backend %s", backend_id)
        return {"status": "unregistered", "backend_id": backend_id}

    @app.post("/lb/reset-stats")
    async def reset_stats() -> dict:
        registry.reset_stats()
        return {"status": "ok", "strategy": app.state.strategy.name}

    @app.post("/lb/scenario")
    async def set_scenario(payload: ScenarioUpdateRequest) -> dict:
        ds_logger = getattr(app.state, "dataset_logger", None)
        if ds_logger is None:
            return {"status": "disabled", "scenario": payload.scenario}
        previous = ds_logger.scenario
        ds_logger.set_scenario(payload.scenario)
        logger.info("Switched dataset scenario label: %s -> %s", previous, payload.scenario)
        return {"previous": previous, "scenario": ds_logger.scenario, "rows_written": ds_logger.rows_written}

    @app.get("/lb/metrics")
    async def lb_metrics() -> dict:
        """Return latest backend resource metrics + rolling LB window stats."""
        rows = []
        now = time.monotonic()
        for b in registry.all_backends():
            rows.append({
                "backend_id": b.backend_id,
                "capacity": b.capacity,
                "healthy": b.healthy,
                "active_connections": b.active_connections,
                "metric_age_ms": b.metric_age_ms(now=now),
                "ewma_latency_ms": (
                    round(b.ewma_latency_ms, 2) if b.ewma_latency_ms is not None else None
                ),
                "window": b.window_stats(window_s=metrics_window_s, now=now),
                "backend_metrics": b.latest_metrics,
            })
        return {
            "strategy": app.state.strategy.name,
            "metrics_rows_written": (
                app.state.metrics_collector.rows_written
                if getattr(app.state, "metrics_collector", None) is not None
                else 0
            ),
            "backends": rows,
        }

    # --- Catch-all reverse proxy ---

    @app.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    )
    async def proxy_request(request: Request, full_path: str) -> Response:
        lb_start = time.perf_counter()
        body = await request.body()
        req_headers = _filter_headers(request.headers, HOP_BY_HOP_REQUEST_HEADERS)
        query_str = request.url.query
        target_suffix = f"/{full_path}" + (f"?{query_str}" if query_str else "")
        method = request.method.upper()
        req_features = extract_request_features(full_path, query_str)
        ds_logger = getattr(app.state, "dataset_logger", None)

        tried: set[str] = set()
        last_error: Exception | None = None
        last_was_timeout = False
        attempts = 0
        max_attempts = 1 + app.state.max_retries

        while attempts < max_attempts:
            candidates = registry.healthy_backends(exclude=tried)
            if app.state.max_concurrent_per_backend is not None:
                cap_limit = app.state.max_concurrent_per_backend
                candidates = [b for b in candidates if b.active_connections < cap_limit]
            if not candidates:
                break

            backend = app.state.strategy.select(candidates, req_features=req_features)
            tried.add(backend.backend_id)
            attempts += 1
            target_url = f"{backend.url}{target_suffix}"

            # Capture strictly pre-dispatch state BEFORE incrementing active_connections
            # or awaiting the upstream call (zero data leakage).
            pre_features = (
                build_candidate_features(backend, req_features, window_s=metrics_window_s)
                if ds_logger is not None
                else None
            )

            registry.mark_request_start(backend.backend_id)
            attempt_start = time.perf_counter()
            ended = False
            try:
                upstream_resp = await app.state.client.request(
                    method=method,
                    url=target_url,
                    headers=req_headers,
                    content=body if body else None,
                    timeout=app.state.request_timeout_s,
                )
                latency_ms = (time.perf_counter() - attempt_start) * 1000.0
                # Treat 5xx upstream failures as errors so they don't skew EWMA latency.
                is_upstream_error = upstream_resp.status_code >= 500
                registry.mark_request_end(
                    backend.backend_id,
                    latency_ms=latency_ms,
                    is_error=is_upstream_error,
                )
                ended = True

                if ds_logger is not None and pre_features is not None:
                    ds_logger.log_request(
                        backend_id=backend.backend_id,
                        strategy_name=app.state.strategy.name,
                        req_features=req_features,
                        pre_dispatch_features=pre_features,
                        status_code=upstream_resp.status_code,
                        is_error=is_upstream_error,
                        attempts=attempts,
                        target_latency_ms=latency_ms,
                    )

                resp_headers = _filter_headers(
                    upstream_resp.headers, HOP_BY_HOP_RESPONSE_HEADERS
                )
                total_lb_ms = (time.perf_counter() - lb_start) * 1000.0
                resp_headers["X-LB-Backend-Id"] = backend.backend_id
                resp_headers["X-LB-Strategy"] = app.state.strategy.name
                resp_headers["X-LB-Time-Ms"] = f"{total_lb_ms:.2f}"
                resp_headers["X-LB-Attempts"] = str(attempts)
                return Response(
                    content=upstream_resp.content,
                    status_code=upstream_resp.status_code,
                    headers=resp_headers,
                )
            except httpx.TimeoutException as exc:
                last_error = exc
                last_was_timeout = True
                registry.mark_request_end(backend.backend_id, latency_ms=None, is_error=True)
                ended = True
                logger.warning(
                    "Timeout forwarding %s %s to %s (attempt %d/%d)",
                    method,
                    target_suffix,
                    backend.backend_id,
                    attempts,
                    max_attempts,
                )
                # Only retry timeouts on idempotent methods to avoid duplicate side effects.
                if method not in IDEMPOTENT_METHODS:
                    break
            except httpx.RequestError as exc:
                last_error = exc
                last_was_timeout = False
                registry.mark_request_end(backend.backend_id, latency_ms=None, is_error=True)
                ended = True
                logger.warning(
                    "Transport error forwarding %s %s to %s (attempt %d/%d): %s",
                    method,
                    target_suffix,
                    backend.backend_id,
                    attempts,
                    max_attempts,
                    exc,
                )
                # Retry connection failures on idempotent methods (or before bytes were sent).
                if method not in IDEMPOTENT_METHODS and not isinstance(exc, httpx.ConnectError):
                    break
            finally:
                # Guarantee active_connections never leaks (e.g., client disconnect / cancellation).
                if not ended:
                    registry.mark_request_end(backend.backend_id, latency_ms=None, is_error=True)

        if attempts == 0:
            raise HTTPException(
                status_code=503,
                detail="No healthy backend servers available",
            )
        status_code = 504 if last_was_timeout else 502
        raise HTTPException(
            status_code=status_code,
            detail=f"All backend attempts failed ({attempts}): {type(last_error).__name__}",
        )

    return app


def parse_backends_arg(raw: str) -> list[tuple[str, str, float]]:
    """
    Parse comma-separated backend specs of the form:
        id=url|capacity
    Example:
        backend-a=http://127.0.0.1:8001|1.5,backend-b=http://127.0.0.1:8002|1.0
    """
    parsed: list[tuple[str, str, float]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, rest = item.split("=", 1)
        if "|" in rest:
            url, cap_str = rest.split("|", 1)
            capacity = float(cap_str)
        else:
            url, capacity = rest, 1.0
        parsed.append((name.strip(), url.strip(), capacity))
    if not parsed:
        raise ValueError("No valid backends parsed from --backends")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ILB asynchronous reverse proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--strategy",
        default="round_robin",
        choices=ALL_STRATEGIES,
        help="Initial routing algorithm.",
    )
    parser.add_argument(
        "--backends",
        default=None,
        help="Optional backend list: id=url|capacity,... (defaults to local 8001/8002/8003).",
    )
    parser.add_argument("--health-interval", type=float, default=2.0)
    parser.add_argument("--health-timeout", type=float, default=1.0)
    parser.add_argument("--request-timeout", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--enable-metrics", action="store_true", help="Enable background MetricsCollector.")
    parser.add_argument("--metrics-interval", type=float, default=0.5)
    parser.add_argument("--metrics-window", type=float, default=5.0)
    parser.add_argument("--metrics-csv", default=None, help="Optional CSV output path for collected metrics.")
    parser.add_argument("--dataset-csv", default=None, help="Optional CSV path for pre-dispatch ML training rows.")
    parser.add_argument("--scenario", default="default", help="Initial scenario label for dataset logging.")
    parser.add_argument("--max-concurrent-per-backend", type=int, default=None, help="Optional per-backend overload cap.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backends = parse_backends_arg(args.backends) if args.backends else DEFAULT_BACKENDS
    print(
        f"[STARTUP] Load balancer on http://{args.host}:{args.port} "
        f"(strategy={args.strategy}, backends={len(backends)}, metrics={args.enable_metrics})"
    )
    app = create_lb_app(
        backends=backends,
        strategy_name=args.strategy,
        health_interval_s=args.health_interval,
        health_timeout_s=args.health_timeout,
        request_timeout_s=args.request_timeout,
        max_retries=args.max_retries,
        enable_metrics_collector=args.enable_metrics,
        metrics_interval_s=args.metrics_interval,
        metrics_window_s=args.metrics_window,
        metrics_csv_path=args.metrics_csv,
        dataset_csv_path=args.dataset_csv,
        dataset_scenario=args.scenario,
        max_concurrent_per_backend=args.max_concurrent_per_backend,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
