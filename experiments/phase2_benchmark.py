"""
Phase 2 benchmark: compare conventional routing algorithms across distinct
workload scenarios (including a backend failure/fallback test).

Spawns 3 heterogeneous backends (capacity 1.5 / 1.0 / 0.6) and 1 load balancer
process on isolated ports (default: LB=8200, backends=8201-8203) so it never
collides with manually running servers on 8000-8003.

Usage:
    python -m experiments.phase2_benchmark
    python -m experiments.phase2_benchmark --base-port 8301
"""

import argparse
import asyncio
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass

import httpx

STRATEGIES = ["round_robin", "random", "least_connections", "least_response_time"]

DEFAULT_BACKEND_SPECS = [
    ("backend-a", 0, 1.5),
    ("backend-b", 1, 1.0),
    ("backend-c", 2, 0.6),
]


@dataclass
class ReqResult:
    latency_ms: float
    backend_id: str | None
    attempts: int
    ok: bool


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


async def wait_ready(client: httpx.AsyncClient, url: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.15)
    raise RuntimeError(f"Service did not become ready at {url} within {timeout_s}s")


async def run_workload(
    client: httpx.AsyncClient,
    lb_url: str,
    paths: list[str],
    concurrency: int,
) -> tuple[list[ReqResult], float]:
    """Run a bounded-concurrency list of HTTP GET paths and return (results, elapsed_s)."""
    sem = asyncio.Semaphore(concurrency)

    async def worker(path: str) -> ReqResult:
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.get(f"{lb_url}{path}")
                ms = (time.perf_counter() - t0) * 1000.0
                return ReqResult(
                    latency_ms=ms,
                    backend_id=resp.headers.get("X-LB-Backend-Id"),
                    attempts=int(resp.headers.get("X-LB-Attempts", 1)),
                    ok=resp.status_code == 200,
                )
            except httpx.HTTPError:
                ms = (time.perf_counter() - t0) * 1000.0
                return ReqResult(latency_ms=ms, backend_id=None, attempts=0, ok=False)

    start = time.perf_counter()
    results = list(await asyncio.gather(*(worker(p) for p in paths)))
    elapsed_s = time.perf_counter() - start
    return results, elapsed_s


def format_row(strategy: str, results: list[ReqResult], elapsed_s: float) -> str:
    ok_res = [r for r in results if r.ok]
    err_rate = ((len(results) - len(ok_res)) / max(1, len(results))) * 100.0
    lat = [r.latency_ms for r in ok_res]
    throughput = len(ok_res) / max(elapsed_s, 1e-6)
    counts = Counter(r.backend_id for r in ok_res if r.backend_id)
    dist = f"{counts.get('backend-a', 0)}/{counts.get('backend-b', 0)}/{counts.get('backend-c', 0)}"
    return (
        f"{strategy:<21} "
        f"{statistics.mean(lat) if lat else 0.0:>7.1f} "
        f"{percentile(lat, 95):>7.1f} "
        f"{percentile(lat, 99):>7.1f} "
        f"{throughput:>8.1f} "
        f"{err_rate:>6.1f}% "
        f"{dist:>13}"
    )


def print_header() -> None:
    hdr = f"{'Strategy':<21} {'Mean':>7} {'P95':>7} {'P99':>7} {'RPS':>8} {'Err%':>7} {'Dist(a/b/c)':>13}"
    print(hdr)
    print("-" * len(hdr))


def spawn_proc(cmd: list[str], name: str) -> tuple[subprocess.Popen, object]:
    # Use a temp file (not PIPE) so chatty INFO logs never fill the 64 KB
    # OS pipe buffer and deadlock the server's event loop.
    err_file = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_file, text=True)
    time.sleep(0.35)
    if proc.poll() is not None:
        err_file.seek(0)
        err = err_file.read().strip()
        err_file.close()
        raise RuntimeError(f"Failed to start {name} (exit {proc.returncode}): {err}")
    return proc, err_file


async def run_all(lb_url: str, backend_procs: list[subprocess.Popen], backend_ids: list[str]) -> None:
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=50)
    async with httpx.AsyncClient(timeout=20.0, limits=limits) as client:
        await wait_ready(client, f"{lb_url}/lb/health")

        # Global warmup so TCP keep-alive connections and FastAPI routes are warm.
        print("[WARMUP] Sending 9 warmup requests across backends...")
        await client.post(f"{lb_url}/lb/strategy", json={"strategy": "round_robin"})
        await run_workload(client, lb_url, ["/light"] * 9, concurrency=3)

        scenarios = [
            (
                "Scenario A: Steady Heterogeneous Compute (conc=3, n=48, /compute?complexity=1)",
                ["/compute?complexity=1"] * 48,
                3,
                [],
            ),
            (
                "Scenario B: Burst / Thundering Herd (conc=12, n=48, /compute?complexity=1, pre-warmed LRT)",
                ["/compute?complexity=1"] * 48,
                12,
                ["/compute?complexity=1"] * 6,  # Seed EWMA so LRT already favors backend-a
            ),
            (
                "Scenario C: Mixed Complexity (conc=6, n=60, 2:1 /light vs /compute?complexity=3)",
                ["/light", "/light", "/compute?complexity=3"] * 20,
                6,
                ["/light", "/light", "/light", "/compute?complexity=3", "/compute?complexity=3", "/compute?complexity=3"],
            ),
        ]

        for title, paths, conc, prewarm in scenarios:
            print(f"\n=== {title} ===")
            print_header()
            for strat in STRATEGIES:
                await client.post(f"{lb_url}/lb/reset-stats")
                await client.post(f"{lb_url}/lb/strategy", json={"strategy": strat})
                if prewarm:
                    # Run prewarm sequentially with RR first so all 3 backends get an EWMA observation,
                    # then switch to the strategy under test without resetting EWMA.
                    await client.post(f"{lb_url}/lb/strategy", json={"strategy": "round_robin"})
                    await run_workload(client, lb_url, prewarm, concurrency=1)
                    await client.post(f"{lb_url}/lb/strategy", json={"strategy": strat})
                results, elapsed_s = await run_workload(client, lb_url, paths, concurrency=conc)
                print(format_row(strat, results, elapsed_s))

        # Scenario D: Kill backend-c mid-run and observe fallback + health detection.
        print("\n=== Scenario D: Backend Failure & Fallback (terminating backend-c) ===")
        await client.post(f"{lb_url}/lb/reset-stats")
        await client.post(f"{lb_url}/lb/strategy", json={"strategy": "round_robin"})

        slow_idx = backend_ids.index("backend-c")
        backend_procs[slow_idx].terminate()
        backend_procs[slow_idx].wait(timeout=3)

        # Send 18 requests right after crash (before health checker finishes 2 probes).
        results, elapsed_s = await run_workload(client, lb_url, ["/light"] * 18, concurrency=3)
        retries = sum(1 for r in results if r.attempts > 1)
        print_header()
        print(format_row("round_robin (fail)", results, elapsed_s))
        print(f"Requests rescued by retry/fallback: {retries}/{len(results)}")

        # Wait briefly for health checker (interval=0.5s, threshold=2 -> ~1.5s) to mark backend-c unhealthy.
        await asyncio.sleep(1.8)
        status = (await client.get(f"{lb_url}/lb/status")).json()
        health_map = {b["backend_id"]: b["healthy"] for b in status["backends"]}
        print(f"Health map after ~1.8s: {health_map}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 2 conventional load balancer.")
    parser.add_argument(
        "--base-port",
        type=int,
        default=8201,
        help="Starting port for backends; LB runs on base_port - 1 (default: LB=8200, backends=8201-8203).",
    )
    args = parser.parse_args()
    lb_port = args.base_port - 1
    lb_url = f"http://127.0.0.1:{lb_port}"

    procs: list[subprocess.Popen] = []
    err_files: list = []
    backend_procs: list[subprocess.Popen] = []
    backend_ids: list[str] = []
    backend_specs: list[str] = []

    try:
        print(
            f"[BENCH] Spawning LB (:{lb_port}) and 3 backends "
            f"(:{args.base_port}, :{args.base_port+1}, :{args.base_port+2})..."
        )
        for bid, offset, cap in DEFAULT_BACKEND_SPECS:
            port = args.base_port + offset
            cmd = [
                sys.executable, "-m", "backends.server",
                "--id", bid, "--port", str(port), "--capacity", str(cap),
            ]
            p, ef = spawn_proc(cmd, bid)
            procs.append(p)
            err_files.append(ef)
            backend_procs.append(p)
            backend_ids.append(bid)
            backend_specs.append(f"{bid}=http://127.0.0.1:{port}|{cap}")

        lb_cmd = [
            sys.executable, "-m", "load_balancer.proxy",
            "--port", str(lb_port),
            "--backends", ",".join(backend_specs),
            "--health-interval", "0.5",
            "--health-timeout", "0.5",
            "--max-retries", "1",
        ]
        lb_proc, lb_err = spawn_proc(lb_cmd, "load_balancer")
        procs.append(lb_proc)
        err_files.append(lb_err)

        asyncio.run(run_all(lb_url, backend_procs, backend_ids))
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in err_files:
            f.close()
        print("[BENCH] Stopped spawned LB and backend servers.")


if __name__ == "__main__":
    main()
