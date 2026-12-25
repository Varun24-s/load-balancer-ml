"""
Phase 4 orchestrator: runs all Locust scenarios against the live load balancer,
logs leak-free pre-dispatch supervised examples using Round Robin (unbiased
exploration), injects backend degradation & recovery mid-run, and runs the
preprocessing + chronological split pipeline.

Usage:
    python -m experiments.phase4_generate_dataset
    python -m experiments.phase4_generate_dataset --base-port 8401
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from ml.preprocess import run_preprocessing

DEFAULT_BACKENDS = [
    ("backend-a", 0, 1.5),
    ("backend-b", 1, 1.0),
    ("backend-c", 2, 0.6),
]

SCENARIOS = [
    "stable",
    "spike",
    "ramp",
    "heterogeneous",
    "periodic",      # Held out for unseen generalization testing
    "degradation",   # Held out for unseen generalization testing
]

RAW_DATASET_CSV = Path("data/phase4_raw_dataset.csv")
METRICS_CSV = Path("data/phase4_metrics.csv")


def spawn_proc(
    cmd: list[str],
    name: str,
    env: dict | None = None,
) -> tuple[subprocess.Popen, object]:
    # Disk-backed temp file avoids the 64 KB OS pipe deadlock caught in Phase 2.
    err_file = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_file, text=True, env=env)
    time.sleep(0.35)
    if proc.poll() is not None:
        err_file.seek(0)
        err = err_file.read().strip()
        err_file.close()
        raise RuntimeError(f"Failed to start {name} (exit {proc.returncode}): {err}")
    return proc, err_file


def wait_ready(url: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = client.get(url)
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
    raise RuntimeError(f"Service did not become ready at {url} within {timeout_s}s")


def run_locust_scenario(
    scenario: str,
    lb_url: str,
    backend_a_url: str,
    locust_bin: str,
) -> None:
    with httpx.Client(timeout=5.0) as client:
        resp = client.post(f"{lb_url}/lb/scenario", json={"scenario": scenario})
        resp.raise_for_status()

    env = os.environ.copy()
    env["ILB_SCENARIO"] = scenario
    cmd = [
        locust_bin,
        "-f", "traffic/locustfile.py",
        "--headless",
        "--host", lb_url,
        "--only-summary",
        "--exit-code-on-error", "0",
    ]
    print(f"[PHASE4] Running Locust scenario={scenario!r}...")
    out_file = tempfile.TemporaryFile(mode="w+")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=out_file, stderr=subprocess.STDOUT, text=True, env=env)

    degraded = False
    recovered = False
    try:
        with httpx.Client(timeout=5.0) as client:
            while proc.poll() is None:
                elapsed = time.monotonic() - t0
                if scenario == "degradation":
                    if not degraded and elapsed >= 5.0:
                        print("  [CHAOS] Throttling backend-a capacity: 1.5 -> 0.4")
                        client.post(f"{backend_a_url}/admin/capacity", json={"capacity": 0.4})
                        degraded = True
                    elif not recovered and elapsed >= 12.0:
                        print("  [CHAOS] Recovering backend-a capacity: 0.4 -> 1.5")
                        client.post(f"{backend_a_url}/admin/capacity", json={"capacity": 1.5})
                        recovered = True
                time.sleep(0.25)
    finally:
        if scenario == "degradation" and degraded and not recovered:
            try:
                with httpx.Client(timeout=3.0) as client:
                    client.post(f"{backend_a_url}/admin/capacity", json={"capacity": 1.5})
            except httpx.HTTPError:
                pass
        if proc.returncode != 0:
            out_file.seek(0)
            tail = out_file.read()[-800:]
            out_file.close()
            raise RuntimeError(f"Locust scenario {scenario} failed (exit {proc.returncode}):\n{tail}")
        out_file.close()

    # Brief pause so rolling metrics settle between scenarios.
    time.sleep(1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 4 supervised dataset via Locust.")
    parser.add_argument("--base-port", type=int, default=8401)
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    lb_port = args.base_port - 1
    lb_url = f"http://127.0.0.1:{lb_port}"
    backend_a_url = f"http://127.0.0.1:{args.base_port}"
    locust_bin = str(Path(sys.executable).parent / "locust")

    for csv_path in (RAW_DATASET_CSV, METRICS_CSV):
        if csv_path.exists():
            csv_path.unlink()

    procs: list[subprocess.Popen] = []
    err_files: list = []
    specs: list[str] = []

    try:
        print(f"[PHASE4] Spawning LB (:{lb_port}) and 3 backends (:{args.base_port}-{args.base_port+2})...")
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
            "--strategy", "round_robin",   # Unbiased exploration across healthy backends
            "--backends", ",".join(specs),
            "--health-interval", "1.0",
            "--health-timeout", "1.0",
            "--enable-metrics",
            "--metrics-interval", "0.25",
            "--metrics-window", "3.0",
            "--metrics-csv", str(METRICS_CSV),
            "--dataset-csv", str(RAW_DATASET_CSV),
            "--scenario", "warmup",
        ]
        lb_proc, lb_err = spawn_proc(lb_cmd, "load_balancer")
        procs.append(lb_proc)
        err_files.append(lb_err)

        wait_ready(f"{lb_url}/lb/health")
        # Warm up metrics buffer + TCP connections before logging scenarios.
        print("[PHASE4] Warming up backends and metrics buffer...")
        with httpx.Client(timeout=10.0) as client:
            for _ in range(9):
                client.get(f"{lb_url}/light")
        time.sleep(1.5)

        for scenario in SCENARIOS:
            run_locust_scenario(scenario, lb_url, backend_a_url, locust_bin)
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
        print("[PHASE4] Stopped spawned LB and backend servers.")

    run_preprocessing(raw_csv=RAW_DATASET_CSV, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
