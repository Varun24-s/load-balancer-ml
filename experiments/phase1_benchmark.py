"""
Phase 1 benchmark: characterize heterogeneous backend servers across
endpoints, request complexities, and increasing concurrency.

Usage:
    # Option A: Benchmark 3 backends you already started on ports 8001-8003
    python -m experiments.phase1_benchmark

    # Option B: Auto-spawn the 3 backends for the duration of the benchmark
    python -m experiments.phase1_benchmark --spawn

    # Option C: Auto-spawn on custom ports (avoids colliding with running servers)
    python -m experiments.phase1_benchmark --spawn --base-port 8101
"""

import argparse
import asyncio
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

import httpx

DEFAULT_BACKENDS = [
    {"id": "backend-a", "offset": 0, "capacity": 1.5},
    {"id": "backend-b", "offset": 1, "capacity": 1.0},
    {"id": "backend-c", "offset": 2, "capacity": 0.6},
]


def build_backends(base_port: int) -> list[dict]:
    return [
        {"id": b["id"], "port": base_port + b["offset"], "capacity": b["capacity"]}
        for b in DEFAULT_BACKENDS
    ]


@dataclass
class Sample:
    end_to_end_ms: float
    server_ms: float
    queue_ms: float
    proc_ms: float
    ok: bool
    status: int | None = None

    @property
    def overhead_ms(self) -> float:
        return max(0.0, self.end_to_end_ms - self.server_ms)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank-interpolated percentile (works without NumPy in Phase 1)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


async def timed_get(client: httpx.AsyncClient, url: str) -> Sample:
    t0 = time.perf_counter()
    try:
        resp = await client.get(url)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            return Sample(e2e_ms, 0.0, 0.0, 0.0, ok=False, status=resp.status_code)
        return Sample(
            end_to_end_ms=e2e_ms,
            server_ms=float(resp.headers.get("X-Server-Time-Ms", 0.0)),
            queue_ms=float(resp.headers.get("X-Queue-Wait-Ms", 0.0)),
            proc_ms=float(resp.headers.get("X-Processing-Ms", 0.0)),
            ok=True,
            status=resp.status_code,
        )
    except httpx.HTTPError:
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        return Sample(e2e_ms, 0.0, 0.0, 0.0, ok=False, status=None)


async def wait_until_ready(client: httpx.AsyncClient, base_url: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = await client.get(f"{base_url}/health")
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.15)
    raise RuntimeError(f"Backend did not become ready at {base_url}/health within {timeout_s}s")


def summarize_row(label: str, backend_id: str, samples: list[Sample]) -> str:
    ok_samples = [s for s in samples if s.ok]
    errors = len(samples) - len(ok_samples)
    if not ok_samples:
        statuses = sorted({str(s.status) if s.status is not None else "conn" for s in samples})
        err_tag = f"ERR({','.join(statuses)})"
        return f"{label:<22} {backend_id:<10} {err_tag:>17} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {errors:>4}"
    e2e = [s.end_to_end_ms for s in ok_samples]
    q = [s.queue_ms for s in ok_samples]
    proc = [s.proc_ms for s in ok_samples]
    ovh = [s.overhead_ms for s in ok_samples]
    return (
        f"{label:<22} {backend_id:<10} "
        f"{statistics.mean(e2e):>8.1f} "
        f"{percentile(e2e, 95):>8.1f} "
        f"{percentile(e2e, 99):>8.1f} "
        f"{statistics.mean(q):>8.1f} "
        f"{statistics.mean(proc):>8.1f} "
        f"{statistics.mean(ovh):>8.1f} "
        f"{errors:>4}"
    )


async def run_benchmarks(backends: list[dict]) -> None:
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=50)
    async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
        for b in backends:
            base = f"http://127.0.0.1:{b['port']}"
            await wait_until_ready(client, base)

        header = (
            f"{'Workload':<22} {'Backend':<10} "
            f"{'Mean':>8} {'P95':>8} {'P99':>8} {'Queue':>8} {'Proc':>8} {'Net/Ovh':>8} {'Err':>4}"
        )
        print("\n=== Experiment 1: Single-Request Baseline (ms, 5 sequential trials) ===")
        print(header)
        print("-" * len(header))
        paths = [
            "/light",
            "/data?size_kb=16",
            "/data?size_kb=64",
            "/compute?complexity=1",
            "/compute?complexity=3",
        ]
        for path in paths:
            for b in backends:
                url = f"http://127.0.0.1:{b['port']}{path}"
                samples = [await timed_get(client, url) for _ in range(5)]
                print(summarize_row(path, b["id"], samples))

        print("\n=== Experiment 2: Concurrency Sweep on /compute?complexity=1 (ms) ===")
        print(header)
        print("-" * len(header))
        for conc in (1, 2, 4, 8, 12):
            for b in backends:
                url = f"http://127.0.0.1:{b['port']}/compute?complexity=1"
                samples = await asyncio.gather(*(timed_get(client, url) for _ in range(conc)))
                print(summarize_row(f"conc={conc}", b["id"], list(samples)))

        print("\n=== Experiment 3: /health Responsiveness Under Saturation (backend-c, 8x /compute) ===")
        slow_base = f"http://127.0.0.1:{backends[2]['port']}"
        compute_tasks = [timed_get(client, f"{slow_base}/compute?complexity=2") for _ in range(8)]

        async def probe_health() -> Sample:
            await asyncio.sleep(0.05)
            return await timed_get(client, f"{slow_base}/health")

        results = await asyncio.gather(*compute_tasks, probe_health())
        health_sample = results[-1]
        print(
            f"/health during burst -> end_to_end={health_sample.end_to_end_ms:.1f} ms | "
            f"queue={health_sample.queue_ms:.1f} ms | proc={health_sample.proc_ms:.1f} ms"
        )
        print(
            f"/compute burst (n=8) -> mean_e2e={statistics.mean(s.end_to_end_ms for s in results[:-1]):.1f} ms | "
            f"mean_queue={statistics.mean(s.queue_ms for s in results[:-1]):.1f} ms"
        )


def spawn_backends(backends: list[dict]) -> tuple[list[subprocess.Popen], list]:
    procs: list[subprocess.Popen] = []
    err_files: list = []
    for b in backends:
        cmd = [
            sys.executable,
            "-m",
            "backends.server",
            "--id",
            b["id"],
            "--port",
            str(b["port"]),
            "--capacity",
            str(b["capacity"]),
        ]
        # Use a temp file (not PIPE) so chatty INFO logs never fill the 64 KB
        # OS pipe buffer and deadlock the server's event loop.
        err_file = tempfile.TemporaryFile(mode="w+")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_file, text=True)
        procs.append(proc)
        err_files.append(err_file)

    # Brief check to fail loudly if any spawned server died immediately.
    time.sleep(0.5)
    for b, proc, err_file in zip(backends, procs, err_files):
        if proc.poll() is not None:
            err_file.seek(0)
            err = err_file.read().strip()
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for f in err_files:
                f.close()
            raise RuntimeError(
                f"Spawned {b['id']} on port {b['port']} exited early (code {proc.returncode}).\n"
                f"{err}\nHint: retry with --base-port 8101 if ports 8001-8003 are already in use."
            )
    return procs, err_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 1 backend servers.")
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Automatically launch the 3 backend processes and stop them when done.",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=8001,
        help="Starting TCP port for backend-a/b/c (default: 8001 -> 8001, 8002, 8003).",
    )
    args = parser.parse_args()
    backends = build_backends(args.base_port)

    procs: list[subprocess.Popen] = []
    err_files: list = []
    try:
        if args.spawn:
            ports = ", ".join(str(b["port"]) for b in backends)
            print(f"[BENCH] Spawning 3 backend servers (ports {ports})...")
            procs, err_files = spawn_backends(backends)
        asyncio.run(run_benchmarks(backends))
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
        if procs:
            print("[BENCH] Stopped spawned backend servers.")


if __name__ == "__main__":
    main()
