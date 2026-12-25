"""
Phase 3: Multi-regime metrics collection + Exploratory Data Analysis (EDA).

Spawns 3 heterogeneous backends (capacity 1.5 / 1.0 / 0.6) and the load
balancer with MetricsCollector enabled (using round_robin to avoid routing-
induced sampling bias), executes a 6-regime workload (~30s total), saves:
  - data/phase3_metrics.csv   (time-series metrics scraped every 0.25s)
  - data/phase3_requests.csv  (per-request latency decomposition)
and generates 4 publication-style EDA figures under reports/phase3/.

Usage:
    python -m experiments.phase3_collect_and_eda
    python -m experiments.phase3_collect_and_eda --skip-collect   # re-plot existing CSVs
"""

import argparse
import asyncio
import csv
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_BACKENDS = [
    ("backend-a", 0, 1.5),
    ("backend-b", 1, 1.0),
    ("backend-c", 2, 0.6),
]

BACKEND_COLORS = {
    "backend-a": "#1f77b4",
    "backend-b": "#ff7f0e",
    "backend-c": "#d62728",
}

METRICS_CSV = Path("data/phase3_metrics.csv")
REQUESTS_CSV = Path("data/phase3_requests.csv")
PLOTS_DIR = Path("reports/phase3")


def spawn_proc(cmd: list[str], name: str) -> tuple[subprocess.Popen, object]:
    # Disk-backed temp file avoids the 64 KB stderr pipe deadlock caught in Phase 2.
    err_file = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_file, text=True)
    time.sleep(0.35)
    if proc.poll() is not None:
        err_file.seek(0)
        err = err_file.read().strip()
        err_file.close()
        raise RuntimeError(f"Failed to start {name} (exit {proc.returncode}): {err}")
    return proc, err_file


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


async def run_regime(
    client: httpx.AsyncClient,
    lb_url: str,
    regime: str,
    paths: list[tuple[str, str, int, int]],
    concurrency: int,
    t_origin: float,
) -> list[dict]:
    """Run a batch of (path, endpoint_label, complexity, size_kb) requests."""
    sem = asyncio.Semaphore(concurrency)

    async def one(spec: tuple[str, str, int, int]) -> dict:
        path, endpoint, complexity, size_kb = spec
        async with sem:
            t0 = time.perf_counter()
            now_iso = datetime.now(timezone.utc).isoformat()
            try:
                resp = await client.get(f"{lb_url}{path}")
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "timestamp_iso": now_iso,
                    "elapsed_s": round(time.monotonic() - t_origin, 3),
                    "regime": regime,
                    "backend_id": resp.headers.get("X-LB-Backend-Id", "unknown"),
                    "endpoint": endpoint,
                    "complexity": complexity,
                    "size_kb": size_kb,
                    "status": resp.status_code,
                    "end_to_end_ms": round(e2e_ms, 2),
                    "server_ms": float(resp.headers.get("X-Server-Time-Ms", 0.0)),
                    "queue_ms": float(resp.headers.get("X-Queue-Wait-Ms", 0.0)),
                    "proc_ms": float(resp.headers.get("X-Processing-Ms", 0.0)),
                }
            except httpx.HTTPError:
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "timestamp_iso": now_iso,
                    "elapsed_s": round(time.monotonic() - t_origin, 3),
                    "regime": regime,
                    "backend_id": "error",
                    "endpoint": endpoint,
                    "complexity": complexity,
                    "size_kb": size_kb,
                    "status": 0,
                    "end_to_end_ms": round(e2e_ms, 2),
                    "server_ms": 0.0,
                    "queue_ms": 0.0,
                    "proc_ms": 0.0,
                }

    return list(await asyncio.gather(*(one(s) for s in paths)))


async def collect_workload(lb_url: str) -> None:
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=50)
    all_req_rows: list[dict] = []
    async with httpx.AsyncClient(timeout=20.0, limits=limits) as client:
        await wait_ready(client, f"{lb_url}/lb/health")
        t_origin = time.monotonic()

        print("[COLLECT] Regime 1/6: Idle baseline (3s)...")
        await asyncio.sleep(3.0)

        print("[COLLECT] Regime 2/6: Light I/O (conc=3, n=45)...")
        rows = await run_regime(
            client, lb_url, "light", [("/light", "light", 0, 0)] * 45, 3, t_origin
        )
        all_req_rows.extend(rows)

        print("[COLLECT] Regime 3/6: Steady compute (conc=4, n=45)...")
        rows = await run_regime(
            client, lb_url, "steady_compute", [("/compute?complexity=1", "compute", 1, 0)] * 45, 4, t_origin
        )
        all_req_rows.extend(rows)

        print("[COLLECT] Regime 4/6: Heavy compute burst (conc=10, n=48)...")
        rows = await run_regime(
            client, lb_url, "heavy_burst", [("/compute?complexity=2", "compute", 2, 0)] * 48, 10, t_origin
        )
        all_req_rows.extend(rows)

        print("[COLLECT] Regime 5/6: Mixed workload (conc=5, n=60)...")
        mixed = [
            ("/light", "light", 0, 0),
            ("/data?size_kb=32", "data", 0, 32),
            ("/compute?complexity=2", "compute", 2, 0),
            ("/data?size_kb=64", "data", 0, 64),
            ("/compute?complexity=1", "compute", 1, 0),
        ] * 12
        rows = await run_regime(client, lb_url, "mixed", mixed, 5, t_origin)
        all_req_rows.extend(rows)

        print("[COLLECT] Regime 6/6: Cooldown / recovery (3s)...")
        await asyncio.sleep(3.0)

    REQUESTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(REQUESTS_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_req_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_req_rows)
    print(f"[COLLECT] Saved {len(all_req_rows)} request rows to {REQUESTS_CSV}")


def run_eda() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.read_csv(METRICS_CSV)
    req_df = pd.read_csv(REQUESTS_CSV)

    # Filter successful requests for latency modeling analysis
    req_ok = req_df[req_df["status"] == 200].copy()
    req_ok["overhead_ms"] = (req_ok["end_to_end_ms"] - req_ok["server_ms"]).clip(lower=0.0)

    print("\n================ PHASE 3 EDA SUMMARY ================")
    print(f"Metrics CSV:  {len(metrics_df)} rows, {len(metrics_df.columns)} cols | path={METRICS_CSV}")
    print(f"Requests CSV: {len(req_df)} rows ({len(req_ok)} HTTP 200) | path={REQUESTS_CSV}")

    # Missingness and scrape health
    print("\n--- Scrape Health & Missingness (metrics CSV) ---")
    scrape_rate = metrics_df["scrape_ok"].mean() * 100.0
    print(f"Scrape success rate: {scrape_rate:.1f}%")
    print(
        f"Metric age (ms): mean={metrics_df['metric_age_ms'].mean():.1f}, "
        f"p95={metrics_df['metric_age_ms'].quantile(0.95):.1f}, "
        f"max={metrics_df['metric_age_ms'].max():.1f}"
    )
    print(
        f"Scrape latency (ms): mean={metrics_df['scrape_latency_ms'].mean():.2f}, "
        f"p95={metrics_df['scrape_latency_ms'].quantile(0.95):.2f}"
    )
    na_cols = metrics_df.isna().sum()
    na_cols = na_cols[na_cols > 0]
    print("Columns with NaN (expected during idle before traffic):", dict(na_cols))

    # Per-backend latency & resource summary
    print("\n--- Per-Backend Request Latency Summary (ms) ---")
    b_summary = req_ok.groupby("backend_id")["end_to_end_ms"].agg(
        count="count",
        mean="mean",
        std="std",
        median="median",
        p95=lambda s: np.percentile(s, 95),
        p99=lambda s: np.percentile(s, 99),
        max="max",
        skew=lambda s: s.skew(),
    ).round(1)
    print(b_summary.to_string())

    print("\n--- Per-Regime Request Summary (ms) ---")
    r_summary = req_ok.groupby("regime").agg(
        count=("end_to_end_ms", "count"),
        mean_e2e=("end_to_end_ms", "mean"),
        p95_e2e=("end_to_end_ms", lambda s: np.percentile(s, 95)),
        mean_queue=("queue_ms", "mean"),
        mean_proc=("proc_ms", "mean"),
        mean_overhead=("overhead_ms", "mean"),
    ).round(1)
    print(r_summary.to_string())

    print("\n--- Per-Backend Resource Summary (active scrapes) ---")
    active_m = metrics_df[metrics_df["window_requests"] > 0]
    res_summary = active_m.groupby("backend_id")[
        ["cpu_percent", "memory_mb", "in_flight", "active_workers", "rps", "avg_latency_ms", "p95_latency_ms"]
    ].agg(["mean", "max"]).round(1)
    print(res_summary.to_string())

    # Correlation analysis (Spearman captures monotonic nonlinear queueing better than Pearson!)
    # Drop constant columns (e.g., metric_age_ms when all scrapes succeed) so heatmaps have no NaN bands.
    corr_candidates = [
        ("capacity", "cap"),
        ("cpu_percent", "cpu%"),
        ("memory_mb", "mem"),
        ("in_flight", "in_flt"),
        ("active_workers", "wrkrs"),
        ("active_connections", "conns"),
        ("rps", "rps"),
        ("metric_age_ms", "age_ms"),
        ("avg_latency_ms", "avg_lat"),
        ("p95_latency_ms", "p95_lat"),
        ("ewma_latency_ms", "ewma"),
    ]
    base_df = metrics_df[[c for c, _ in corr_candidates]].dropna(subset=["avg_latency_ms"])
    kept = [(c, lbl) for c, lbl in corr_candidates if base_df[c].nunique(dropna=True) > 1]
    corr_cols = [c for c, _ in kept]
    short_labels = [lbl for _, lbl in kept]
    corr_df = base_df[corr_cols]
    pearson = corr_df.corr(method="pearson")
    spearman = corr_df.corr(method="spearman")

    print("\n--- Correlation with avg_latency_ms, p95_latency_ms & ewma_latency_ms ---")
    drop_targets = [t for t in ("avg_latency_ms", "p95_latency_ms", "ewma_latency_ms") if t in pearson.index]
    corr_table = pd.DataFrame({
        "pearson_avg": pearson["avg_latency_ms"],
        "spearman_avg": spearman["avg_latency_ms"],
        "pearson_p95": pearson["p95_latency_ms"],
        "spearman_p95": spearman["p95_latency_ms"],
        "pearson_ewma": pearson["ewma_latency_ms"],
        "spearman_ewma": spearman["ewma_latency_ms"],
    }).drop(index=drop_targets).round(3)
    print(corr_table.sort_values("spearman_ewma", ascending=False).to_string())

    # --- Plot 1: Time-series metrics ---
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Phase 3: Backend Resource & Latency Time-Series (Round Robin)", fontsize=14, fontweight="bold")
    panel_specs = [
        ("cpu_percent", "CPU Utilization (%)"),
        ("in_flight", "Backend In-Flight Requests"),
        ("p95_latency_ms", "Rolling P95 Latency (ms)"),
        ("rps", "Rolling RPS (3s window)"),
    ]
    for ax, (col, ylabel) in zip(axes, panel_specs):
        for bid, grp in metrics_df.groupby("backend_id"):
            grp = grp.sort_values("elapsed_s")
            ax.plot(
                grp["elapsed_s"],
                grp[col],
                label=bid,
                color=BACKEND_COLORS.get(bid, None),
                linewidth=1.8,
                alpha=0.9,
            )
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", ncol=3, fontsize=9)
    axes[-1].set_xlabel("Elapsed Time (seconds)")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p1 = PLOTS_DIR / "01_timeseries_metrics.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # --- Plot 2: Correlation heatmaps (Pearson vs Spearman) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), constrained_layout=True)
    fig.suptitle("Phase 3: Metric Correlations (Pearson Linear vs Spearman Monotonic)", fontsize=14, fontweight="bold")
    for ax, mat, title in [(axes[0], pearson, "Pearson r"), (axes[1], spearman, "Spearman rho")]:
        im = ax.imshow(mat.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        ax.set_title(title)
        ax.set_xticks(range(len(short_labels)))
        ax.set_yticks(range(len(short_labels)))
        ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(short_labels, fontsize=9)
        for i in range(len(short_labels)):
            for j in range(len(short_labels)):
                val = mat.values[i, j]
                txt_color = "white" if abs(val) > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=txt_color)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.82, pad=0.02)
    p2 = PLOTS_DIR / "02_correlation_heatmap.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # --- Plot 3: Latency distributions ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase 3: Per-Request End-to-End Latency Distributions", fontsize=14, fontweight="bold")
    for bid in sorted(req_ok["backend_id"].unique()):
        vals = req_ok[req_ok["backend_id"] == bid]["end_to_end_ms"]
        axes[0].hist(vals, bins=25, alpha=0.45, label=f"{bid} (p95={np.percentile(vals, 95):.0f} ms)",
                     color=BACKEND_COLORS.get(bid, None), edgecolor="white")
    axes[0].set_title("Histogram by Backend Capacity")
    axes[0].set_xlabel("End-to-End Latency (ms)")
    axes[0].set_ylabel("Request Count")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    endpoints = sorted(req_ok["endpoint"].unique())
    box_data = [req_ok[req_ok["endpoint"] == ep]["end_to_end_ms"].values for ep in endpoints]
    axes[1].boxplot(box_data, tick_labels=endpoints, patch_artist=True)
    axes[1].set_title("Latency Spread by Endpoint Type")
    axes[1].set_ylabel("End-to-End Latency (ms)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = PLOTS_DIR / "03_latency_distributions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # --- Plot 4: Capacity & Bottleneck Identification ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("Phase 3: Capacity & Bottleneck Identification", fontsize=14, fontweight="bold")

    for bid in sorted(active_m["backend_id"].unique()):
        sub = active_m[active_m["backend_id"] == bid]
        axes[0].scatter(sub["cpu_percent"], sub["avg_latency_ms"], alpha=0.65,
                        color=BACKEND_COLORS.get(bid, None), label=bid, s=28)
    axes[0].set_title("CPU % vs Avg Latency")
    axes[0].set_xlabel("CPU Utilization (%)")
    axes[0].set_ylabel("Rolling Avg Latency (ms)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    for bid in sorted(active_m["backend_id"].unique()):
        sub = active_m[active_m["backend_id"] == bid]
        axes[1].scatter(sub["active_connections"], sub["p95_latency_ms"], alpha=0.65,
                        color=BACKEND_COLORS.get(bid, None), label=bid, s=28)
    axes[1].set_title("Active Connections vs P95 Latency")
    axes[1].set_xlabel("LB Active Connections")
    axes[1].set_ylabel("Rolling P95 Latency (ms)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.35)

    for bid in sorted(req_ok["backend_id"].unique()):
        sub = req_ok[req_ok["backend_id"] == bid]
        axes[2].scatter(sub["server_ms"], sub["overhead_ms"], alpha=0.55,
                        color=BACKEND_COLORS.get(bid, None), label=bid, s=22)
    axes[2].set_title("Server Time vs Non-Timer Overhead")
    axes[2].set_xlabel("Server Middleware Time (ms)")
    axes[2].set_ylabel("E2E - Server Time (ms) [Net + GIL]")
    axes[2].legend()
    axes[2].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = PLOTS_DIR / "04_capacity_and_bottlenecks.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    print(f"\n[EDA] Saved plots to {PLOTS_DIR}/:")
    for p in (p1, p2, p3, p4):
        print(f"  - {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Phase 3 metrics and run EDA.")
    parser.add_argument("--base-port", type=int, default=8301)
    parser.add_argument("--skip-collect", action="store_true", help="Reuse existing CSVs and re-run EDA only.")
    args = parser.parse_args()

    if not args.skip_collect:
        if METRICS_CSV.exists():
            METRICS_CSV.unlink()
        lb_port = args.base_port - 1
        lb_url = f"http://127.0.0.1:{lb_port}"
        procs: list[subprocess.Popen] = []
        err_files: list = []
        specs: list[str] = []
        try:
            print(f"[COLLECT] Spawning LB (:{lb_port}) and 3 backends (:{args.base_port}-{args.base_port+2})...")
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
                "--metrics-csv", str(METRICS_CSV),
            ]
            lb_proc, lb_err = spawn_proc(lb_cmd, "load_balancer")
            procs.append(lb_proc)
            err_files.append(lb_err)
            asyncio.run(collect_workload(lb_url))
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
            print("[COLLECT] Stopped spawned LB and backend servers.")

    run_eda()


if __name__ == "__main__":
    main()
