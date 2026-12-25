"""
Generate the comprehensive multi-page technical report PDF at:
    reports/ILB_Technical_Report.pdf

Uses Matplotlib's PdfPages (no extra dependencies) and embeds the actual
generated Phase 3, Phase 5, and Phase 8 figures alongside verified metrics.

Usage:
    python -m experiments.build_report_pdf
"""

from pathlib import Path

import matplotlib
import matplotlib.image as mpimg

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

OUT_PDF = Path("reports/ILB_Technical_Report.pdf")


def _new_page(title: str, subtitle: str = "") -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(8.5, 11.0), facecolor="white")
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.88])
    ax.axis("off")
    fig.text(0.07, 0.955, title, fontsize=15, fontweight="bold", color="#111827")
    if subtitle:
        fig.text(0.07, 0.933, subtitle, fontsize=9.5, color="#4b5563")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.922, 0.922], color="#d1d5db", linewidth=1.0))
    return fig, ax


def _add_footer(fig: plt.Figure, page_num: int, total_pages: int) -> None:
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.045, 0.045], color="#e5e7eb", linewidth=0.8))
    fig.text(
        0.07,
        0.025,
        "Intelligent ML-Based Load Balancer (ILB) — Portfolio Technical Report",
        fontsize=8,
        color="#6b7280",
    )
    fig.text(
        0.93,
        0.025,
        f"Page {page_num} of {total_pages}",
        fontsize=8,
        color="#6b7280",
        ha="right",
    )


def _draw_table(
    ax: plt.Axes,
    headers: list[str],
    rows: list[list[str]],
    y_top: float,
    row_h: float = 0.028,
    col_widths: list[float] | None = None,
) -> float:
    n_cols = len(headers)
    if col_widths is None:
        col_widths = [1.0 / n_cols] * n_cols
    x_starts = [0.0]
    for w in col_widths[:-1]:
        x_starts.append(x_starts[-1] + w)

    # Header bar
    ax.add_patch(plt.Rectangle((0.0, y_top - row_h), 1.0, row_h, facecolor="#1f2937", edgecolor="none"))
    for x, w, h in zip(x_starts, col_widths, headers):
        ax.text(x + 0.01, y_top - row_h * 0.55, h, fontsize=8, fontweight="bold", color="white", va="center")

    y = y_top - row_h
    for r_idx, row in enumerate(rows):
        bg = "#f9fafb" if r_idx % 2 == 0 else "#ffffff"
        ax.add_patch(plt.Rectangle((0.0, y - row_h), 1.0, row_h, facecolor=bg, edgecolor="#e5e7eb", linewidth=0.5))
        for x, val in zip(x_starts, row):
            ax.text(x + 0.01, y - row_h * 0.55, val, fontsize=7.8, color="#111827", va="center")
        y -= row_h
    return y


def _embed_image(fig: plt.Figure, img_path: Path, rect: list[float], caption: str = "") -> None:
    if not img_path.exists():
        return
    img_ax = fig.add_axes(rect)
    img_ax.imshow(mpimg.imread(img_path))
    img_ax.axis("off")
    if caption:
        fig.text(rect[0] + rect[2] / 2.0, rect[1] - 0.015, caption, fontsize=8, color="#4b5563", ha="center")


def build_pdf() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    total_pages = 5

    with PdfPages(OUT_PDF) as pdf:
        # ---------------- PAGE 1: Executive Summary & Architecture ----------------
        fig, ax = _new_page(
            "Intelligent ML-Based Load Balancer (ILB)",
            "End-to-End Asynchronous Systems Engineering & Applied Deep Learning Portfolio Report",
        )
        y = 0.97
        sections = [
            (
                "1. Project Objective & Central Hypothesis",
                "This project implements, instruments, and benchmarks an asynchronous HTTP reverse-proxy load balancer\n"
                "across 3 heterogeneous local FastAPI backend processes (capacities 1.5, 1.0, and 0.6). Rather than\n"
                "assuming ML routing is universally superior, the system establishes empirically when ML helps,\n"
                "when conventional policies win, how inference overhead compares to gains, and how fallback behaves\n"
                "under unseen traffic shifts and backend failures.",
            ),
            (
                "2. Key Findings (Verified on Live Multi-Process Benchmarks)",
                "• Mixed Heterogeneous Workloads: ml_adaptive achieved 100.9 ± 0.6 ms mean latency (242.9 ms P95,\n"
                "  54.6 RPS) — 21.4% lower mean latency and 46.9% lower P95 than least_connections (128.3 ms).\n"
                "• Homogeneous Compute Bursts: weighted_round_robin (206.8 ± 4.5 ms, 53.8 RPS) slightly outperformed\n"
                "  ml_mlp (211.7 ± 5.4 ms, 48.7 RPS), while pure least_response_time suffered a feedback stampede (480.4 ms).\n"
                "• Hidden Backend Degradation (backend-a 1.5 -> 0.4): least_connections led cleanly (122.6 ± 0.7 ms,\n"
                "  46.9 RPS), beating weighted_round_robin (273.4 ms) and ml_adaptive (163.6 ms, biased by static capacity).",
            ),
            (
                "3. System Architecture (Pure Python Local Multi-Process)",
                "Client / Locust  -->  FastAPI Reverse Proxy (load_balancer/proxy.py, shared httpx.AsyncClient)\n"
                "                        |-- Routing Engine: RR, WRR, Random, LC, LRT, MLP, LSTM, Deep Ensemble, Adaptive\n"
                "                        |-- BackendRegistry: active_connections, EWMA latency, rolling windows, lag buffer\n"
                "                        |-- HealthChecker: concurrent /health probes with failure/recovery hysteresis\n"
                "                        |-- MetricsCollector: non-blocking psutil /metrics scrapes -> CSV + staleness\n"
                "                        --> Backends A (:8001, 1.5), B (:8002, 1.0), C (:8003, 0.6) [33/33 pytest passing]",
            ),
        ]
        for heading, body in sections:
            ax.text(0.0, y, heading, fontsize=11, fontweight="bold", color="#1e3a8a", va="top")
            y -= 0.032
            ax.text(0.01, y, body, fontsize=8.8, color="#1f2937", va="top", linespacing=1.45, family="sans-serif")
            y -= 0.032 + 0.024 * (body.count("\n") + 1)

        ax.text(0.0, y, "4. Technology Stack & Constraints", fontsize=11, fontweight="bold", color="#1e3a8a", va="top")
        y -= 0.032
        stack_rows = [
            ["Reverse Proxy & Backends", "FastAPI + Uvicorn + httpx.AsyncClient (no Docker/K8s/Redis)"],
            ["ML & Data Processing", "PyTorch (MLP, LSTM, 5-seed Deep Ensemble), scikit-learn, NumPy, Pandas"],
            ["Monitoring & Traffic", "psutil (non-blocking interval=None), CSV logs, Locust 2.48.0"],
            ["Verification & Plots", "pytest (33/33 unit & integration tests passing), Matplotlib"],
        ]
        _draw_table(ax, ["Component", "Technology"], stack_rows, y_top=y, row_h=0.034, col_widths=[0.30, 0.70])
        _add_footer(fig, 1, total_pages)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- PAGE 2: Phases 1 & 2 (Systems & Conventional LB) ----------------
        fig, ax = _new_page(
            "Phases 1 & 2: Backend Heterogeneity & Conventional Routing",
            "Capacity scaling, Python GIL contention, periodic aliasing, and LRT stampedes",
        )
        y = 0.97
        ax.text(0.0, y, "Phase 1: Backend Characterization (Single-Request & Concurrency Sweep)", fontsize=10.5, fontweight="bold", color="#1e3a8a", va="top")
        y -= 0.028
        p1_rows = [
            ["/data?size_kb=64 (seq)", "49.1 ms", "73.2 ms", "118.6 ms (2.42x)"],
            ["/compute?complexity=3 (seq)", "103.4 ms", "153.8 ms", "251.8 ms (2.44x)"],
            ["/compute?complexity=1 (conc=12)", "381.8 ms (P99 472.3)", "548.1 ms (P99 662.3)", "647.7 ms (P99 1023.6)"],
            ["/health during 8x /compute burst", "—", "—", "95.2 ms (GIL contention)"],
        ]
        y = _draw_table(ax, ["Workload", "backend-a (1.5)", "backend-b (1.0)", "backend-c (0.6)"], p1_rows, y_top=y, row_h=0.030, col_widths=[0.34, 0.21, 0.21, 0.24])

        y -= 0.035
        ax.text(0.0, y, "Phase 2: Conventional Routing Benchmarks (Steady, Burst, Mixed, Failure)", fontsize=10.5, fontweight="bold", color="#1e3a8a", va="top")
        y -= 0.028
        p2_rows = [
            ["Steady Compute (conc=3)", "round_robin", "84.0", "194.4", "34.7", "16/16/16"],
            ["Steady Compute (conc=3)", "least_connections", "54.1", "92.0", "53.7", "22/16/10"],
            ["Steady Compute (conc=3)", "least_response_time", "97.6", "211.0", "30.4", "37/8/3"],
            ["Burst (conc=12, pre-warmed)", "least_connections", "198.6", "387.1", "55.3", "22/16/10"],
            ["Burst (conc=12, pre-warmed)", "least_response_time", "520.7", "1048.9", "19.5", "12/15/21 (stampede)"],
            ["Mixed 2:1 (conc=6)", "round_robin", "416.6", "1561.1", "12.8", "20/20/20 (aliasing)"],
            ["Mixed 2:1 (conc=6)", "least_connections", "101.4", "480.9", "54.2", "30/15/15"],
            ["Crash fallback (backend-c killed)", "round_robin (fail)", "17.7", "24.2", "159.8", "9/9/0 (0.0% err)"],
        ]
        y = _draw_table(ax, ["Scenario", "Strategy", "Mean (ms)", "P99 (ms)", "RPS", "Dist (a/b/c)"], p2_rows, y_top=y, row_h=0.029, col_widths=[0.27, 0.21, 0.11, 0.11, 0.09, 0.21])

        y -= 0.035
        ax.text(0.0, y, "Key Systems Insights & Real Bugs Fixed", fontsize=10.5, fontweight="bold", color="#1e3a8a", va="top")
        y -= 0.028
        insights_p2 = (
            "1. LRT Oscillatory Stampede: Under conc=12, pure LRT read stale EWMA values, dogpiled backend-a, spiked\n"
            "   its EWMA, then stampeded backend-b and finally backend-c (inverted 12/15/21 split, 19.5 RPS).\n"
            "2. Round Robin Periodic Aliasing: A 3-step repeating workload across 3 backends sent 100% of heavy\n"
            "   /compute?complexity=3 requests to slow backend-c (12.8 RPS, 1561.1 ms P99).\n"
            "3. 64 KB stderr Pipe Deadlock Fixed: Spawning servers with unread stderr=subprocess.PIPE filled the\n"
            "   64 KB macOS pipe buffer after ~600 INFO logs, blocking logging and freezing the LB event loop.\n"
            "4. Health Hysteresis: Because /health spiked to 95.2 ms under GIL load, requiring 2 consecutive\n"
            "   failures/successes prevented false-positive health flapping while still isolating crashed servers in ~1.8s."
        )
        ax.text(0.01, y, insights_p2, fontsize=8.5, color="#1f2937", va="top", linespacing=1.45)
        _add_footer(fig, 2, total_pages)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- PAGE 3: Phase 3 (Monitoring & EDA) ----------------
        fig, ax = _new_page(
            "Phase 3: Observability & Exploratory Data Analysis",
            "144 non-blocking psutil scrapes (100% success) & 198 per-request latency decompositions",
        )
        y = 0.97
        ax.text(
            0.0,
            y,
            "Spearman Correlations vs. EWMA Latency: capacity (-0.647), in_flight (+0.457), active_connections (+0.448),\n"
            "cpu_percent (+0.397), memory_mb (+0.253). LB active_connections tracks backend in_flight at r = 0.96 (rho = 0.98),\n"
            "providing a zero-scrape-lag signal even when CPU% pins at a 100% GIL ceiling.",
            fontsize=8.6,
            color="#1f2937",
            va="top",
            linespacing=1.45,
        )
        _embed_image(fig, Path("reports/phase3/01_timeseries_metrics.png"), [0.06, 0.45, 0.88, 0.36], "Figure 1: Multi-regime time series (note rolling P95 lag after burst ends at t=7.5s)")
        _embed_image(fig, Path("reports/phase3/04_capacity_and_bottlenecks.png"), [0.06, 0.11, 0.88, 0.28], "Figure 2: CPU% saturation at 100% vs. active_connections & GIL/network overhead")
        _add_footer(fig, 3, total_pages)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- PAGE 4: Phases 4 & 5 (Dataset & ML Models) ----------------
        fig, ax = _new_page(
            "Phases 4 & 5: Leak-Free Dataset & Predictive Modeling",
            "2,940 balanced Locust samples (980/backend) -> chronological + unseen splits -> LR, RF, MLP, LSTM",
        )
        y = 0.97
        p5_rows = [
            ["MLP_curr_Huber (18 feats)", "1.78s", "0.035 ms", "43.14", "29.51 / 58.04", "39.86 / 89.37", "38.32", "41.84"],
            ["MLP_full_Huber (34 feats)", "1.60s", "0.035 ms", "43.18", "30.70 / 59.21", "41.43 / 90.29", "39.86", "43.46"],
            ["MLP_curr_MSE (18 feats)", "1.80s", "0.035 ms", "46.67", "31.37 / 56.79", "43.53 / 88.93", "42.71", "44.60"],
            ["LSTM_seq_Huber ([N,5,4]+18)", "2.46s", "0.287 ms", "46.06", "34.01 / 70.16", "41.74 / 91.57", "41.25", "42.36"],
            ["RandomForest (depth=10)", "0.33s", "16.499 ms", "49.32", "38.53 / 67.52", "43.26 / 82.79", "48.11", "36.99"],
            ["Ridge (alpha=100.0)", "0.03s", "0.090 ms", "57.97", "46.88 / 67.80", "50.63 / 86.26", "50.31", "51.03"],
            ["LinearRegression (OLS)", "0.03s", "0.129 ms", "61.49", "49.10 / 69.44", "52.69 / 87.10", "52.15", "53.39"],
        ]
        y = _draw_table(
            ax,
            ["Model", "Train", "Infer (3c)", "Val MAE", "Chrono MAE/R", "Unseen MAE/R", "Periodic", "Degrad"],
            p5_rows,
            y_top=y,
            row_h=0.028,
            col_widths=[0.24, 0.06, 0.09, 0.08, 0.175, 0.175, 0.09, 0.09],
        )
        y -= 0.025
        ax.text(
            0.0,
            y,
            "• Huber > MSE: Reduces MAE by 1.9–4.7 ms by limiting tail-spike gradient distortion.\n"
            "• MLP (18 feats) > LSTM & RF: Runs in 35 µs (~475x faster than RF) and achieves lowest chrono & unseen MAE.\n"
            "• 5-member Deep Ensemble (ml/train_ensemble.py): chrono MAE = 29.21 ms, unseen MAE = 39.28 ms.",
            fontsize=8.5,
            color="#1f2937",
            va="top",
            linespacing=1.45,
        )
        _embed_image(fig, Path("reports/phase5/03_model_comparison.png"), [0.06, 0.12, 0.88, 0.44], "Figure 3: Phase 5 accuracy, inference-latency trade-off, and unseen scenario generalization")
        _add_footer(fig, 4, total_pages)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- PAGE 5: Phases 6-8 (Final Benchmark & Conclusions) ----------------
        fig, ax = _new_page(
            "Phases 6–8: Intelligent Routing & Final 9-Strategy Evaluation",
            "Multi-trial comparison across mixed, burst, and hidden degradation workloads",
        )
        _embed_image(fig, Path("reports/phase8/01_final_comparison.png"), [0.06, 0.50, 0.88, 0.37], "Figure 4: Phase 8 final benchmark (mean ± std across repeated trials)")

        y = 0.46
        ax.text(0.0, y, "Consolidated Conclusions & Honest Limitations", fontsize=10.5, fontweight="bold", color="#1e3a8a", va="top")
        y -= 0.030
        conclusions = (
            "1. ML excels when request cost varies (mixed_heterogeneous): ml_adaptive cut mean latency to 100.9 ± 0.6 ms\n"
            "   (242.9 ms P95, 54.6 RPS) vs. least_connections (128.3 ms, 457.1 ms P95) and round_robin (149.4 ms).\n"
            "2. Static weights suffice under uniform bursts (compute_burst): weighted_round_robin (206.8 ± 4.5 ms,\n"
            "   53.8 RPS) matched/beat ML with zero model overhead when capacities were accurate.\n"
            "3. Reactive least_connections wins hidden degradation (degraded_backend_a): least_connections achieved\n"
            "   122.6 ± 0.7 ms (46.9 RPS) while ml_adaptive (163.6 ms) and WRR (273.4 ms) were misled by stale capacity=1.5.\n"
            "4. Future Improvement: Replace static `capacity` in the feature vector with an online effective-capacity\n"
            "   estimator (EWMA throughput/latency ratio) so ML adapts instantly to silent hardware throttling."
        )
        ax.text(0.01, y, conclusions, fontsize=8.5, color="#1f2937", va="top", linespacing=1.48)
        _add_footer(fig, 5, total_pages)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"[PDF] Generated {OUT_PDF} ({total_pages} pages)")


if __name__ == "__main__":
    build_pdf()
