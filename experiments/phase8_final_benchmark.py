"""
Phase 8 Final Consolidated Benchmark:
Compares all 9 routing strategies (5 conventional + 4 ML) under identical
workloads, including repeated trials (mean +/- std) and unseen backend
degradation chaos.

Saves:
  - reports/phase8/final_benchmark.csv
  - reports/phase8/01_final_comparison.png

Usage:
    python -m experiments.phase8_final_benchmark
    python -m experiments.phase8_final_benchmark --base-port 8501
"""

import argparse
import asyncio
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import httpx
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRATEGIES = [
    "random",
    "round_robin",
    "weighted_round_robin",
    "least_connections",
    "least_response_time",
    "ml_mlp",
    "ml_lstm",
    "ml_uncertainty",
    "ml_adaptive",
]

DEFAULT_BACKENDS = [
    ("backend-a", 0, 1.5),
    ("backend-b", 1, 1.0),
    ("backend-c", 2, 0.6),
]

REPORTS_DIR = Path("reports/phase8")


def spawn_proc(cmd: list[str], name: str) -> tuple[subprocess.Popen, object]:
    err_file = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_file, text=True)
    time.sleep(0.4)
    if proc.poll() is not None:
        err_file.seek(0)
        err = err_file.read().strip()
        err_file.close()
        raise RuntimeError(f"Failed to start {name} (exit {proc.returncode}): {err}")
    return proc, err_file


async def wait_ready(client: httpx.AsyncClient, url: str, timeout_s: float = 12.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.15)
    raise RuntimeError(f"Service not ready at {url}")


async def run_batch(
    client: httpx.AsyncClient,
    lb_url: str,
    paths: list[str],
    concurrency: int,
) -> tuple[list[float], list[str], int, float]:
    sem = asyncio.Semaphore(concurrency)

    async def one(p: str) -> tuple[float, str | None, bool]:
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.get(f"{lb_url}{p}")
                ms = (time.perf_counter() - t0) * 1000.0
                return ms, resp.headers.get("X-LB-Backend-Id"), resp.status_code == 200
            except httpx.HTTPError:
                return (time.perf_counter() - t0) * 1000.0, None, False

    t_start = time.perf_counter()
    res = await asyncio.gather(*(one(p) for p in paths))
    elapsed_s = time.perf_counter() - t_start

    latencies = [ms for ms, _, ok in res if ok]
    backends = [bid for _, bid, ok in res if ok and bid]
    errors = sum(1 for _, _, ok in res if not ok)
    return latencies, backends, errors, elapsed_s


async def run_suite(lb_url: str, backend_a_url: str) -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    limits = httpx.Limits(max_connections=120, max_keepalive_connections=60)
    records: list[dict] = []

    mixed_paths = ["/light", "/light", "/data?size_kb=32", "/compute?complexity=3"] * 12
    burst_paths = ["/compute?complexity=1"] * 45
    degrad_paths = ["/light", "/compute?complexity=2", "/data?size_kb=32"] * 15

    async with httpx.AsyncClient(timeout=20.0, limits=limits) as client:
        await wait_ready(client, f"{lb_url}/lb/health")
        # Warmup connections and metrics collector buffers
        await client.post(f"{lb_url}/lb/strategy", json={"strategy": "round_robin"})
        await run_batch(client, lb_url, ["/light"] * 12, concurrency=3)
        await asyncio.sleep(0.8)

        scenarios = [
            ("mixed_heterogeneous", mixed_paths, 6, 3, False),
            ("compute_burst", burst_paths, 12, 2, False),
            ("degraded_backend_a", degrad_paths, 6, 2, True),
        ]

        for scen_name, paths, conc, n_trials, degrade_a in scenarios:
            print(f"\n=== Phase 8 Scenario: {scen_name} (conc={conc}, n={len(paths)}, trials={n_trials}) ===")
            if degrade_a:
                await client.post(f"{backend_a_url}/admin/capacity", json={"capacity": 0.4})
                await asyncio.sleep(0.6)

            try:
                for strat in STRATEGIES:
                    trial_means, trial_p95s, trial_p99s, trial_rps = [], [], [], []
                    total_errs = 0
                    dist_agg: Counter = Counter()
                    ml_fallbacks = 0
                    ml_inf_ms = 0.0

                    for _ in range(n_trials):
                        await client.post(f"{lb_url}/lb/reset-stats")
                        # Seed 1 observation per backend via RR so LRT & ML start with fresh metrics
                        await client.post(f"{lb_url}/lb/strategy", json={"strategy": "round_robin"})
                        await run_batch(client, lb_url, ["/light"] * 3, concurrency=1)
                        await asyncio.sleep(0.35)

                        await client.post(f"{lb_url}/lb/strategy", json={"strategy": strat})
                        lats, bids, errs, elapsed_s = await run_batch(client, lb_url, paths, concurrency=conc)

                        trial_means.append(statistics.mean(lats))
                        trial_p95s.append(float(np.percentile(lats, 95)))
                        trial_p99s.append(float(np.percentile(lats, 99)))
                        trial_rps.append(len(lats) / max(elapsed_s, 1e-6))
                        total_errs += errs
                        dist_agg.update(bids)

                        st = (await client.get(f"{lb_url}/lb/status")).json()
                        if st.get("ml_telemetry"):
                            ml_fallbacks += st["ml_telemetry"]["total_fallbacks"]
                            ml_inf_ms = st["ml_telemetry"]["last_inference_ms"]

                    row = {
                        "scenario": scen_name,
                        "strategy": strat,
                        "mean_ms": round(float(np.mean(trial_means)), 1),
                        "std_ms": round(float(np.std(trial_means)), 1),
                        "p95_ms": round(float(np.mean(trial_p95s)), 1),
                        "p99_ms": round(float(np.mean(trial_p99s)), 1),
                        "rps": round(float(np.mean(trial_rps)), 1),
                        "errors": total_errs,
                        "dist_a": dist_agg.get("backend-a", 0),
                        "dist_b": dist_agg.get("backend-b", 0),
                        "dist_c": dist_agg.get("backend-c", 0),
                        "ml_fallbacks": ml_fallbacks,
                        "ml_infer_ms": ml_inf_ms,
                    }
                    records.append(row)
                    print(
                        f"  {strat:<22} mean={row['mean_ms']:>5.1f}±{row['std_ms']:<4.1f} ms | "
                        f"p95={row['p95_ms']:>5.1f} | rps={row['rps']:>5.1f} | "
                        f"dist={row['dist_a']}/{row['dist_b']}/{row['dist_c']} | fb={ml_fallbacks}"
                    )
            finally:
                if degrade_a:
                    await client.post(f"{backend_a_url}/admin/capacity", json={})
                    await asyncio.sleep(0.5)

    df = pd.DataFrame(records)
    df.to_csv(REPORTS_DIR / "final_benchmark.csv", index=False)
    plot_results(df)
    return df


def plot_results(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.suptitle("Phase 8: Final 9-Strategy Benchmark (Mean Latency ± Std, Lower is Better)", fontsize=13, fontweight="bold")

    for ax, scen in zip(axes, ["mixed_heterogeneous", "compute_burst", "degraded_backend_a"]):
        sub = df[df["scenario"] == scen].sort_values("mean_ms")
        y_pos = np.arange(len(sub))
        colors = ["#ff7f0e" if s.startswith("ml_") else "#1f77b4" for s in sub["strategy"]]
        ax.barh(y_pos, sub["mean_ms"], xerr=sub["std_ms"], color=colors, alpha=0.88, capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["strategy"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Latency (ms)")
        ax.set_title(scen.replace("_", " ").title())
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_plot = REPORTS_DIR / "01_final_comparison.png"
    fig.savefig(out_plot, dpi=150)
    plt.close(fig)
    print(f"\n[PHASE8] Saved CSV & plot to {REPORTS_DIR}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 consolidated benchmark.")
    parser.add_argument("--base-port", type=int, default=8501)
    args = parser.parse_args()

    lb_port = args.base_port - 1
    lb_url = f"http://127.0.0.1:{lb_port}"
    backend_a_url = f"http://127.0.0.1:{args.base_port}"

    procs: list[subprocess.Popen] = []
    err_files: list = []
    specs: list[str] = []

    try:
        print(f"[PHASE8] Spawning LB (:{lb_port}) and 3 backends (:{args.base_port}-{args.base_port+2})...")
        for bid, offset, cap in DEFAULT_BACKENDS:
            port = args.base_port + offset
            cmd = [
                sys.executable, "-m", "backends.server",
                "--id", bid, "--port", str(port), "--capacity", str(cap),
            ]
            p, ef = spawn_proc(cmd, bid)
            procs.append(p)
            err_files.append(ef)
            specs.append(f"{bid}=http://127.0.0.1:{port}|{cap}")

        lb_cmd = [
            sys.executable, "-m", "load_balancer.proxy",
            "--port", str(lb_port),
            "--strategy", "round_robin",
            "--backends", ",".join(specs),
            "--health-interval", "1.0",
            "--health-timeout", "1.0",
            "--enable-metrics",
            "--metrics-interval", "0.25",
            "--metrics-window", "3.0",
        ]
        lb_proc, lb_err = spawn_proc(lb_cmd, "load_balancer")
        procs.append(lb_proc)
        err_files.append(lb_err)

        asyncio.run(run_suite(lb_url, backend_a_url))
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
        print("[PHASE8] Stopped spawned LB and backend servers.")


if __name__ == "__main__":
    main()
