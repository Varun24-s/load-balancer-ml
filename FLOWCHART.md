# Function Call Flowchart (Phases 1–8)

This document maps the runtime and offline call graphs of the Intelligent ML-Based Load Balancer from the very beginning, explicitly noting the source file for every function and class.

---

## 1. Live Request Lifecycle & Background Loops (Phases 1–4)

```mermaid
flowchart TD
    %% Startup
    LB_MAIN["load_balancer/proxy.py :: main()"] --> LB_APP["load_balancer/proxy.py :: create_lb_app()"]
    LB_APP --> REG_INIT["load_balancer/registry.py :: BackendRegistry.register()"]
    LB_APP --> STRAT_INIT["load_balancer/routing.py :: create_strategy()"]
    LB_APP --> LIFE["load_balancer/proxy.py :: lifespan()"]

    LIFE --> HC_START["load_balancer/health.py :: HealthChecker.start()"]
    LIFE --> MC_START["monitoring/collector.py :: MetricsCollector.start()"]
    LIFE --> DS_OPEN["monitoring/dataset_logger.py :: DatasetLogger.open()"]

    %% Incoming Request Path
    CLIENT["Client / Locust (traffic/locustfile.py :: ILBUser)"] -->|"HTTP GET /light, /compute, /data"| PROXY["load_balancer/proxy.py :: proxy_request()"]
    PROXY --> FILTER_REQ["load_balancer/proxy.py :: _filter_headers()"]
    PROXY --> EXT_REQ["monitoring/dataset_logger.py :: extract_request_features()"]
    PROXY --> HEALTHY["load_balancer/registry.py :: BackendRegistry.healthy_backends()"]
    HEALTHY --> SELECT{"load_balancer/routing.py :: RoutingStrategy.select()<br/>OR load_balancer/ml_routing.py :: MLRoutingStrategy.select()"}

    %% Pre-dispatch feature capture (zero leakage)
    SELECT --> PRE_FEAT["monitoring/dataset_logger.py :: build_candidate_features()"]
    PRE_FEAT --> WIN_STAT["load_balancer/registry.py :: BackendState.window_stats()"]
    PRE_FEAT --> MET_AGE["load_balancer/registry.py :: BackendState.metric_age_ms()"]

    %% ML inference & Phase 7 fallback inside MLRoutingStrategy
    SELECT -->|"ml_mlp / ml_lstm / ml_uncertainty / ml_adaptive"| STD_DICT["ml/model.py :: standardize_feature_dict()"]
    STD_DICT --> ML_FWD["ml/model.py :: LatencyMLP.forward() / LatencyLSTM.forward()"]
    ML_FWD -->|"stale / high U / budget exceeded"| FALLBACK["load_balancer/ml_routing.py :: _record_fallback() -> LeastConnectionsStrategy"]

    %% Forward to Backend
    PROXY --> START_CNT["load_balancer/registry.py :: BackendRegistry.mark_request_start()"]
    PROXY -->|"httpx.AsyncClient.request()"| BE_MW["backends/server.py :: log_requests()"]
    BE_MW --> BE_EP{"backends/server.py ::<br/>light() / compute() / data()"}
    BE_EP --> ACQ["backends/server.py :: acquire_worker()"]
    BE_EP -->|"compute() only"| CPU_WORK["backends/server.py :: _run_cpu_work()"]
    BE_EP -->|"light() / data()"| JIT["backends/server.py :: jittered()"]

    %% Response & Logging
    BE_MW -->|"Response + X-Server-Time-Ms"| PROXY
    PROXY --> END_CNT["load_balancer/registry.py :: BackendRegistry.mark_request_end()"]
    PROXY --> DS_LOG["monitoring/dataset_logger.py :: DatasetLogger.log_request()"]
    PROXY --> FILTER_RESP["load_balancer/proxy.py :: _filter_headers()"]
```

---

## 2. Background Health & Metrics Loops (Phases 2–4)

```mermaid
flowchart LR
    %% Health Loop
    HC_LOOP["load_balancer/health.py :: HealthChecker._run_loop()"] --> HC_ONCE["load_balancer/health.py :: HealthChecker.check_once()"]
    HC_ONCE --> HC_PROBE["load_balancer/health.py :: HealthChecker._probe_backend()"]
    HC_PROBE -->|"GET /health"| BE_HEALTH["backends/server.py :: health()"]
    HC_PROBE --> HC_REC["load_balancer/registry.py :: BackendRegistry.record_health_result()"]

    %% Metrics Loop
    MC_LOOP["monitoring/collector.py :: MetricsCollector._run_loop()"] --> MC_ONCE["monitoring/collector.py :: MetricsCollector.collect_once()"]
    MC_ONCE --> MC_SCRAPE["monitoring/collector.py :: MetricsCollector._scrape_backend()"]
    MC_SCRAPE -->|"GET /metrics"| BE_METRICS["backends/server.py :: metrics()"]
    MC_SCRAPE --> REG_UPD["load_balancer/registry.py :: BackendRegistry.update_backend_metrics()"]
    MC_SCRAPE --> WIN_STAT2["load_balancer/registry.py :: BackendState.window_stats()"]
    MC_ONCE -->|"csv.DictWriter"| CSV_OUT["data/phase3_metrics.csv / phase4_metrics.csv"]
```

---

## 3. Backend Process Startup & Chaos Hook (Phases 1, 3, 4)

```text
backends/server.py :: main()
  ├── backends/server.py :: parse_args()
  └── backends/server.py :: create_app(backend_id, capacity, max_workers)
        ├── middleware: log_requests()          -> adds X-Backend-Id, X-Server-Time-Ms, X-Queue-Wait-Ms, X-Processing-Ms
        ├── GET /health                         -> health() [bypasses semaphore]
        ├── GET /metrics                        -> metrics() [non-blocking psutil cpu_percent(interval=None)]
        ├── POST /admin/capacity                -> update_capacity() [Phase 4/7 chaos throttle & recovery]
        ├── GET /light                          -> light() -> acquire_worker() -> jittered()
        ├── GET /compute                        -> compute() -> acquire_worker() -> asyncio.to_thread(_run_cpu_work)
        └── GET /data                           -> data() -> acquire_worker() -> jittered()
```

---

## 4. Offline Experiment, Dataset & ML Pipeline (Phases 1–5.1)

```mermaid
flowchart TD
    %% Phase 1 & 2 Benchmarks
    P1["experiments/phase1_benchmark.py :: main()"] --> P1_SPAWN["spawn_backends()"] --> P1_RUN["run_benchmarks() -> timed_get() -> summarize_row()"]
    P2["experiments/phase2_benchmark.py :: main()"] --> P2_SPAWN["spawn_proc()"] --> P2_RUN["run_all() -> run_workload() -> format_row()"]

    %% Phase 3 EDA
    P3["experiments/phase3_collect_and_eda.py :: main()"] --> P3_COL["collect_workload() -> run_regime()"]
    P3 --> P3_EDA["run_eda() -> reports/phase3/*.png"]

    %% Phase 4 Locust + Preprocessing
    P4["experiments/phase4_generate_dataset.py :: main()"] --> P4_LOC["run_locust_scenario() -> traffic/locustfile.py :: ScenarioLoadShape.tick()"]
    P4_LOC -->|"degradation scenario"| P4_CHAOS["POST /admin/capacity (backends/server.py :: update_capacity)"]
    P4 --> PREP["ml/preprocess.py :: run_preprocessing()"]
    PREP --> SPLIT["ml/preprocess.py :: split_chronological_by_scenario()"]
    PREP --> STATS["ml/preprocess.py :: fit_preprocess_stats()"]
    PREP --> IMP["ml/preprocess.py :: apply_imputation()"]
    PREP --> SEQ["ml/preprocess.py :: build_sequence_tensor()"]
    PREP --> OUT_FILES["data/processed/{train,val,test_chrono,test_unseen}.csv + preprocess_stats.json + sequence_tensors.npz"]

    %% Phase 5.1 & 5.2
    OUT_FILES --> NB1["notebooks/01_baselines_lr_rf.ipynb"]
    NB1 --> STD_DF["ml/model.py :: standardize_dataframe()"]
    NB1 --> NB1_OUT["reports/phase5/baseline_results.json + 01_baselines_diagnostics.png"]

    OUT_FILES --> NB2["notebooks/02_pytorch_mlp.ipynb"]
    NB2 --> STD_DF2["ml/model.py :: standardize_dataframe()"]
    NB2 --> MLP_CLS["ml/model.py :: LatencyMLP.forward()"]
    NB2 --> NB2_OUT["models/best_mlp.pt + reports/phase5/mlp_results.json + 02_mlp_diagnostics.png"]

    OUT_FILES --> NB3["notebooks/03_pytorch_lstm_and_comparison.ipynb"]
    NB3 --> STD_DF3["ml/model.py :: standardize_dataframe()"]
    NB3 --> LSTM_CLS["ml/model.py :: LatencyLSTM.forward()"]
    NB3 --> NB3_OUT["models/best_lstm.pt + reports/phase5/phase5_model_comparison.csv + 03_model_comparison.png"]

    %% Phase 6-8 Ensemble & Final Benchmark
    OUT_FILES --> ENS["ml/train_ensemble.py :: main() -> train_single_member()"]
    ENS --> ENS_OUT["models/mlp_ensemble.pt"]
    ENS_OUT --> P8["experiments/phase8_final_benchmark.py :: main() -> run_suite()"]
    P8 --> P8_OUT["reports/phase8/final_benchmark.csv + 01_final_comparison.png"]
```

---

## 5. Admin Endpoints Reference (`load_balancer/proxy.py`)

| Route | Handler Function (`load_balancer/proxy.py`) | Calls |
|---|---|---|
| `GET /lb/health` | `lb_health()` | `BackendRegistry.healthy_backends()`, `all_backends()` |
| `GET /lb/status` | `lb_status()` | `BackendRegistry.snapshot()` -> `BackendState.to_dict()` |
| `POST /lb/strategy` | `set_strategy()` | `load_balancer/proxy.py :: build_strategy()` -> `routing.py` / `ml_routing.py` |
| `POST /lb/backends` | `register_backend()` | `BackendRegistry.register()` |
| `DELETE /lb/backends/{backend_id}` | `unregister_backend()` | `BackendRegistry.unregister()` |
| `POST /lb/reset-stats` | `reset_stats()` | `BackendRegistry.reset_stats()` |
| `POST /lb/scenario` | `set_scenario()` | `monitoring/dataset_logger.py :: DatasetLogger.set_scenario()` |
| `GET /lb/metrics` | `lb_metrics()` | `BackendState.metric_age_ms()`, `BackendState.window_stats()` |
