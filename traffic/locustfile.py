"""
Locust traffic generator with controllable workload shapes (Phase 4).

Select the scenario via the ILB_SCENARIO environment variable:
  - stable        : steady baseline traffic (training pool)
  - spike         : baseline -> sudden traffic spike -> cooldown (training pool)
  - ramp          : gradually increasing load toward saturation (training pool)
  - heterogeneous : mixed request complexities across endpoints (training pool)
  - periodic      : sinusoidal wave traffic (HELD OUT for unseen testing)
  - degradation   : steady traffic paired with backend throttle/recovery
                    triggered by experiments/phase4_generate_dataset.py
                    (HELD OUT for unseen testing)

Example standalone run:
    ILB_SCENARIO=spike locust -f traffic/locustfile.py --headless \
        --host http://127.0.0.1:8000 --run-time 15s
"""

import math
import os
import random

from locust import HttpUser, LoadTestShape, between, task

SCENARIO = os.getenv("ILB_SCENARIO", "stable").strip().lower()


class ILBUser(HttpUser):
    """Simulated client issuing mixed-complexity HTTP requests to the LB."""

    # Wait times keep arrival traffic continuous and realistic (open-loop style).
    wait_time = between(0.08, 0.25)

    @task(4)
    def light_request(self) -> None:
        self.client.get("/light", name="/light")

    @task(4)
    def compute_request(self) -> None:
        if SCENARIO == "heterogeneous":
            complexity = random.choice([1, 1, 2, 3, 4, 5])
        else:
            complexity = random.choice([1, 1, 2, 3])
        self.client.get(f"/compute?complexity={complexity}", name="/compute")

    @task(3)
    def data_request(self) -> None:
        if SCENARIO == "heterogeneous":
            size_kb = random.choice([4, 16, 32, 64, 128, 256])
        else:
            size_kb = random.choice([8, 16, 32, 64])
        self.client.get(f"/data?size_kb={size_kb}", name="/data")


class ScenarioLoadShape(LoadTestShape):
    """
    Time-varying virtual user counts for each named workload scenario.

    Durations are intentionally compact (12-16s per scenario) so the full
    multi-scenario dataset collection finishes quickly on a laptop while still
    capturing hundreds of requests per scenario across idle, steady, and queued
    operating regimes.
    """

    def tick(self) -> tuple[int, float] | None:
        t = self.get_run_time()

        if SCENARIO == "stable":
            if t > 14:
                return None
            return (6, 3)

        if SCENARIO == "spike":
            if t > 16:
                return None
            if 4 <= t < 10:
                return (18, 12)  # Sudden flash-crowd burst
            return (4, 4)

        if SCENARIO == "ramp":
            if t > 16:
                return None
            # Linearly ramp from 2 users up to 18 users
            users = max(2, min(18, int(2 + t)))
            return (users, 4)

        if SCENARIO == "heterogeneous":
            if t > 16:
                return None
            return (8, 4)

        if SCENARIO == "periodic":
            if t > 18:
                return None
            # Smooth sinusoidal wave between 3 and 17 users (period = 9s)
            wave = 10 + 7 * math.sin((2.0 * math.pi * t) / 9.0)
            return (max(2, int(round(wave))), 6)

        if SCENARIO == "degradation":
            if t > 18:
                return None
            return (8, 4)

        # Fallback for any custom scenario name
        if t > 12:
            return None
        return (6, 3)
