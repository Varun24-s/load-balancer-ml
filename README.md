# Intelligent ML-Based Load Balancer (ILB)

An end-to-end systems engineering and applied deep learning project that builds, instruments, and rigorously benchmarks an asynchronous HTTP reverse proxy load balancer in pure Python—progressing from heterogeneous FastAPI backends and conventional routing algorithms to leak-free Locust dataset generation, PyTorch latency predictors, Deep Ensemble uncertainty-aware routing, and reliability-guarded adaptive fallback.

> **Architecture & Call Graph:** See [FLOWCHART.md](FLOWCHART.md) for the complete function call flowchart mapped to exact source files across all 8 phases.  
> **Technical Report (PDF):** See [reports/ILB_Technical_Report.pdf](reports/ILB_Technical_Report.pdf) for the 7-page IEEE-style research paper ([reports/ILB_Technical_Report.tex](reports/ILB_Technical_Report.tex), compiled via `tectonic reports/ILB_Technical_Report.tex --outdir reports`).

---

## Key Finding (Hypothesis Tested Honestly)

> *"Does an ML-based load balancer always beat conventional algorithms?"*  
> **No—and proving *when* it wins and *when* it loses is the core contribution of this project:**

- **Where ML wins (`mixed_heterogeneous` workloads):** When incoming requests vary widely in cost (`/light` vs `/data` vs `/compute?complexity=3`), **`ml_adaptive`** (`100.9 ± 0.6 ms` mean, `242.9 ms` P95, `54.6 RPS`) beat `least_connections` (`128.3 ± 21.4 ms`, `457.1 ms` P95, `39.8 RPS`) by **21.4% lower mean latency**, **46.9% lower P95**, and **37.2% higher throughput**—because ML conditions on incoming request features + live queue state before dispatching.
- **Where static capacity wins (`compute_burst` homogeneous load):** Under uniform `/compute?complexity=1` bursts with known accurate capacities, zero-overhead **`weighted_round_robin`** (`206.8 ± 4.5 ms`, `53.8 RPS`) matched or slightly beat `ml_mlp` (`211.7 ± 5.4 ms`, `48.7 RPS`), while pure `least_response_time` collapsed into an oscillatory stampede (`480.4 ± 76.2 ms`, `22.6 RPS`).
- **Where conventional `least_connections` wins (`degraded_backend_a` hidden throttling):** When `backend-a`'s true capacity secretly dropped `1.5 → 0.4`, **`least_connections`** (`122.6 ± 0.7 ms`, `46.9 RPS`) outperformed both `weighted_round_robin` (`273.4 ms`, `21.1 RPS`—blindly trusting stale weights) and `ml_mlp` (`167.2 ms`, `32.1 RPS`—which still saw static `capacity=1.5` in its input features).

---

## System Architecture

```text
Client / Locust Traffic Generator
        │
        ▼
FastAPI Reverse Proxy (load_balancer/proxy.py)
  ├── Shared httpx.AsyncClient connection pool (keep-alive + idempotent retry)
  ├── BackendRegistry (load_balancer/registry.py): health hysteresis, active_connections, EWMA, rolling window, lag buffer
  ├── HealthChecker (load_balancer/health.py): concurrent async /health probes
  ├── MetricsCollector (monitoring/collector.py): non-blocking psutil scrape -> CSV + staleness age
  ├── Routing Engine:
  │     ├── Conventional (load_balancer/routing.py): random, round_robin, weighted_round_robin, least_connections, least_response_time
  │     └── ML + Reliability (load_balancer/ml_routing.py): ml_mlp, ml_lstm, ml_uncertainty (5-seed Deep Ensemble), ml_adaptive
        │
        ▼
3 Heterogeneous FastAPI Backends (backends/server.py)
  ├── backend-a (:8001, capacity=1.5, max_workers=6)
  ├── backend-b (:8002, capacity=1.0, max_workers=4)
  └── backend-c (:8003, capacity=0.6, max_workers=2)
```

---

## Repository Structure

```text
ilb/
├── backends/server.py                     # Parameterized FastAPI backend (/health, /metrics, /light, /compute, /data, /admin/capacity)
├── load_balancer/
│   ├── registry.py                        # BackendState, BackendRegistry, EWMA, hysteresis, rolling windows, lag ring buffer
│   ├── routing.py                         # Conventional strategies (RR, WRR, Random, LC, LRT)
│   ├── ml_routing.py                      # ML strategies (MLP, LSTM, Deep Ensemble uncertainty, adaptive fallback + hysteresis)
│   ├── health.py                          # Concurrent background HealthChecker
│   └── proxy.py                           # FastAPI reverse proxy, dynamic /lb/backends, overload cap, /lb/* admin API
├── monitoring/
│   ├── collector.py                       # Pull-based MetricsCollector -> CSV + metric_age_ms
│   └── dataset_logger.py                  # Shared pre-dispatch feature extractor (zero leakage) + DatasetLogger
├── traffic/locustfile.py                  # Locust workloads: stable, spike, ramp, heterogeneous, periodic, degradation
├── ml/
│   ├── preprocess.py                      # Chronological split, held-out unseen scenarios, train-only stats, sequence tensors
│   ├── model.py                           # Shared LatencyMLP, LatencyLSTM, and standardization helpers
│   └── train_ensemble.py                  # Trains 5-member Deep Ensemble -> models/mlp_ensemble.pt
├── notebooks/
│   ├── 01_baselines_lr_rf.ipynb           # Linear Regression, Ridge, Random Forest baselines & feature importances
│   ├── 02_pytorch_mlp.ipynb               # PyTorch MLP, MSE vs Huber, 34 vs 18 feature ablation -> models/best_mlp.pt
│   └── 03_pytorch_lstm_and_comparison.ipynb # PyTorch LSTM vs all models -> models/best_lstm.pt
├── experiments/                           # Reproducible Phase 1, 2, 3, 4, and 8 benchmark scripts
├── tests/                                 # 33 automated pytest unit & integration tests
├── data/                                  # Collected CSVs & leak-free processed splits
├── models/                                # Saved PyTorch checkpoints (best_mlp.pt, best_lstm.pt, mlp_ensemble.pt)
├── reports/                               # EDA plots (phase3/), ML diagnostics (phase5/), final benchmarks (phase8/)
├── FLOWCHART.md                           # Function call flowchart with exact file paths
└── README.md                              # Project documentation & reproducibility guide
```

---

## Complete Reproducibility Guide

### 1. Environment Setup (Python 3.13 recommended)
```bash
git clone <your-repo-url>
cd ilb
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run All Automated Tests (`33/33`)
```bash
pytest -v
```

### 3. Reproduce Every Phase End-to-End
All experiment scripts automatically spawn isolated backend/LB processes on dedicated ports (`8101+`, `8201+`, `8301+`, `8401+`, `8501+`) and terminate them cleanly on exit.

```bash
# Phase 1: Backend capacity scaling, concurrency sweep & /health saturation (~13s)
python -m experiments.phase1_benchmark --spawn --base-port 8101

# Phase 2: Conventional routing benchmarks + failure/fallback (~30s)
python -m experiments.phase2_benchmark --base-port 8201

# Phase 3: Multi-regime metrics collection + EDA plots in reports/phase3/ (~30s)
python -m experiments.phase3_collect_and_eda --base-port 8301

# Phase 4: Locust 6-scenario dataset generation + chronological preprocessing (~2m)
python -m experiments.phase4_generate_dataset --base-port 8401

# Phase 5: Execute notebooks interactively in Jupyter / VS Code (kernel: Python 3 (.venv))
#   1. notebooks/01_baselines_lr_rf.ipynb
#   2. notebooks/02_pytorch_mlp.ipynb         -> saves models/best_mlp.pt
#   3. notebooks/03_pytorch_lstm_and_comparison.ipynb -> saves models/best_lstm.pt

# Phase 6: Train 5-member Deep Ensemble -> models/mlp_ensemble.pt (~15s)
python -m ml.train_ensemble

# Phase 8: Final 9-strategy consolidated benchmark + plots in reports/phase8/ (~2m)
python -m experiments.phase8_final_benchmark --base-port 8501
```

### 4. Run the Live Load Balancer Manually (Optional)
```bash
# Terminals 1-3: Start 3 heterogeneous backends
python -m backends.server --id backend-a --port 8001 --capacity 1.5
python -m backends.server --id backend-b --port 8002 --capacity 1.0
python -m backends.server --id backend-c --port 8003 --capacity 0.6

# Terminal 4: Start the adaptive ML load balancer
python -m load_balancer.proxy --port 8000 --strategy ml_adaptive --enable-metrics

# Terminal 5: Send traffic & inspect telemetry
curl http://127.0.0.1:8000/compute?complexity=2
curl http://127.0.0.1:8000/lb/status
curl http://127.0.0.1:8000/lb/metrics
```

---

## Measured Experimental Results

### Phase 5 — Offline Latency Prediction (`data/processed/`)
Dataset: `2,940` balanced Round Robin rows (`980` per backend, `0` errors) split chronologically into `train` (`1,240`), `val` (`266`), `test_chrono` (`267`), and completely held-out `test_unseen` (`1,158` across `periodic` + `degradation`).

| Model | Train (s) | Infer 3-cand (ms) | Val MAE | Chrono MAE / RMSE | Unseen MAE / RMSE | `periodic` MAE | `degradation` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MLP_curr_Huber`** (18 feats) | 1.78 | **0.035** | **43.14** | **29.51 / 58.04** | **39.86 / 89.37** | **38.32** | 41.84 |
| `MLP_full_Huber` (34 feats) | 1.60 | 0.035 | 43.18 | 30.70 / 59.21 | 41.43 / 90.29 | 39.86 | 43.46 |
| `MLP_curr_MSE` | 1.80 | 0.035 | 46.67 | 31.37 / 56.79 | 43.53 / 88.93 | 42.71 | 44.60 |
| `LSTM_seq_Huber` | 2.46 | 0.287 | 46.06 | 34.01 / 70.16 | 41.74 / 91.57 | 41.25 | 42.36 |
| `RandomForest(depth=10)` | 0.33 | 16.499 | 49.32 | 38.53 / 67.52 | 43.26 / **82.79** | 48.11 | **36.99** |
| `Ridge(alpha=100.0)` | 0.03 | 0.090 | 57.97 | 46.88 / 67.80 | 50.63 / 86.26 | 50.31 | 51.03 |
| `LinearRegression` | 0.03 | 0.129 | 61.49 | 49.10 / 69.44 | 52.69 / 87.10 | 52.15 | 53.39 |

*5-member Deep Ensemble (`ml/train_ensemble.py`):* `chrono MAE = 29.21 ms` (`U = 3.70 ms`), `unseen MAE = 39.28 ms` (`U = 3.35 ms`).

---

### Phase 8 — Live 9-Strategy End-to-End Benchmark (`reports/phase8/final_benchmark.csv`)

#### Scenario 1: Mixed Heterogeneous (`conc=6`, `n=48`, 3 trials)
| Strategy | Mean ± Std (ms) | P95 (ms) | RPS | Dist (`a/b/c`) |
|---|---:|---:|---:|---:|
| **`ml_adaptive`** | **100.9 ± 0.6** | **242.9** | **54.6** | 58 / 66 / 20 |
| `ml_uncertainty` | 107.8 ± 5.0 | 293.8 | 49.9 | 62 / 67 / 15 |
| `weighted_round_robin` | 121.1 ± 6.8 | 277.6 | 37.6 | 69 / 48 / 27 |
| `ml_mlp` | 122.1 ± 12.9 | 324.7 | 44.5 | 55 / 67 / 22 |
| `ml_lstm` | 122.6 ± 24.3 | 302.7 | 45.4 | 67 / 45 / 32 |
| `least_connections` | 128.3 ± 21.4 | 457.1 | 39.8 | 79 / 46 / 19 |
| `round_robin` | 149.4 ± 10.0 | 464.8 | 33.9 | 48 / 48 / 48 |
| `random` | 171.1 ± 41.4 | 630.3 | 34.5 | 52 / 49 / 43 |
| `least_response_time` | 181.0 ± 22.7 | 435.9 | 32.0 | 79 / 29 / 36 |

#### Scenario 2: Homogeneous Compute Burst (`conc=12`, `n=45`, 2 trials)
| Strategy | Mean ± Std (ms) | P95 (ms) | RPS |
|---|---:|---:|---:|
| **`weighted_round_robin`** | **206.8 ± 4.5** | **265.3** | **53.8** |
| `ml_mlp` | 211.7 ± 5.4 | 290.3 | 48.7 |
| `ml_adaptive` | 233.5 ± 3.8 | 287.8 | 45.9 |
| `ml_uncertainty` | 255.8 ± 44.8 | 338.1 | 45.4 |
| `random` | 273.5 ± 5.8 | 690.8 | 37.4 |
| `round_robin` | 277.6 ± 16.6 | 638.0 | 32.7 |
| `least_connections` | 288.6 ± 82.7 | 499.9 | 40.0 |
| `ml_lstm` | 299.8 ± 56.3 | 422.0 | 37.6 |
| `least_response_time` | 480.4 ± 76.2 | 1002.3 | 22.6 |

#### Scenario 3: Hidden Backend Degradation (`backend-a` throttled `1.5 -> 0.4`, `conc=6`, 2 trials)
| Strategy | Mean ± Std (ms) | P95 (ms) | RPS |
|---|---:|---:|---:|
| **`least_connections`** | **122.6 ± 0.7** | **277.8** | **46.9** |
| `ml_lstm` | 152.1 ± 19.2 | 505.6 | 35.0 |
| `ml_adaptive` | 163.6 ± 1.7 | 620.5 | 32.8 |
| `ml_mlp` | 167.2 ± 6.1 | 643.4 | 32.1 |
| `round_robin` | 195.7 ± 5.5 | 554.9 | 29.2 |
| `least_response_time` | 217.7 ± 6.0 | 592.2 | 26.7 |
| `random` | 235.7 ± 1.5 | 708.1 | 22.6 |
| `weighted_round_robin` | 273.4 ± 0.9 | 1144.3 | 21.1 |

---

## Key Engineering Lessons & Limitations

1. **Real-world systems bugs caught & fixed:**
   - **64 KB OS pipe deadlock:** Spawning FastAPI/Uvicorn servers with unread `stderr=subprocess.PIPE` deadlocked the event loop once INFO logs hit 64 KB; resolved using disk-backed `tempfile.TemporaryFile`.
   - **GIL & `/health` saturation:** Under `conc=12` CPU load, `/health` spiked to `95.2 ms` despite bypassing the semaphore; resolved with consecutive failure/recovery hysteresis (`failure_threshold=2`).
   - **Rolling-window lag:** 3s rolling `avg_latency_ms` lagged behind sudden burst cooldowns, whereas `active_connections` tracked backend `in_flight` at $r=0.96$ with zero scrape latency.
2. **Known Limitations:**
   - Static `capacity` stays fixed in the feature vector even during hidden degradation (`degradation` scenario), explaining why `least_connections` beat ML when `backend-a` was silently throttled.
   - All processes share one laptop's CPU cores; multi-host network jitter is not simulated.

---

## Resume-Ready Summary Bullets (Grounded in Measured Results)

- Built an asynchronous FastAPI/`httpx.AsyncClient` reverse proxy load balancer in Python supporting 5 conventional policies and 4 PyTorch ML policies (`MLP`, `LSTM`, 5-seed Deep Ensemble uncertainty, and reliability-guarded adaptive fallback) with `33/33` passing `pytest` tests.
- Designed a leak-free Locust + `psutil` telemetry pipeline (`2,940` balanced samples, chronological & unseen-scenario splits); trained a Huber-loss PyTorch MLP achieving `29.51 ms` chronological MAE and **`0.035 ms`** 3-candidate inference latency (~475× faster than Random Forest).
- Benchmarked all 9 strategies across mixed, burst, and chaos-degradation workloads: adaptive uncertainty-aware ML routing cut mean latency by **21.4%** (`100.9` vs `128.3 ms`) and P95 by **46.9%** (`242.9` vs `457.1 ms`) under mixed workloads, while empirically establishing when `weighted_round_robin` (homogeneous bursts) and `least_connections` (unseen capacity degradation) remain superior.
