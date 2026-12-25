"""
Conventional routing algorithms for the load balancer.

Each policy implements the same minimal interface: given a non-empty list of
healthy BackendState candidates, return the chosen backend. Keeping routing
pure (stateless with respect to network I/O) makes every strategy trivial to
unit test and swap at runtime.
"""

import random
from abc import ABC, abstractmethod

from load_balancer.registry import BackendState


class RoutingStrategy(ABC):
    """Base class for all backend selection strategies."""

    name: str

    @abstractmethod
    def select(
        self,
        candidates: list[BackendState],
        req_features: dict | None = None,
    ) -> BackendState:
        """Choose one backend from a non-empty list of healthy candidates."""


class RoundRobinStrategy(RoutingStrategy):
    """Cycle sequentially through healthy backends."""

    name = "round_robin"

    def __init__(self) -> None:
        self._index = 0

    def select(
        self,
        candidates: list[BackendState],
        req_features: dict | None = None,
    ) -> BackendState:
        if not candidates:
            raise ValueError("Cannot route: no healthy backend candidates available")
        chosen = candidates[self._index % len(candidates)]
        self._index += 1
        return chosen


class WeightedRoundRobinStrategy(RoutingStrategy):
    """
    Smooth weighted round-robin based on each backend's static capacity.

    Maintains per-backend current weights so traffic spreads smoothly
    (e.g., a, b, a, c, a, b...) instead of sending bursts to one server.
    """

    name = "weighted_round_robin"

    def __init__(self) -> None:
        self._current_weights: dict[str, float] = {}

    def select(
        self,
        candidates: list[BackendState],
        req_features: dict | None = None,
    ) -> BackendState:
        if not candidates:
            raise ValueError("Cannot route: no healthy backend candidates available")
        total_weight = sum(b.capacity for b in candidates)
        best: BackendState | None = None
        best_weight = float("-inf")
        for b in candidates:
            w = self._current_weights.get(b.backend_id, 0.0) + b.capacity
            self._current_weights[b.backend_id] = w
            if w > best_weight:
                best_weight = w
                best = b
        assert best is not None
        self._current_weights[best.backend_id] -= total_weight
        return best


class RandomStrategy(RoutingStrategy):
    """Pick a healthy backend uniformly at random."""

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def select(
        self,
        candidates: list[BackendState],
        req_features: dict | None = None,
    ) -> BackendState:
        if not candidates:
            raise ValueError("Cannot route: no healthy backend candidates available")
        return self._rng.choice(candidates)


class LeastConnectionsStrategy(RoutingStrategy):
    """
    Pick the healthy backend with the fewest active in-flight connections.

    Uses a rotating tie-break cursor so that when multiple backends are tied
    (e.g., all idle at 0 connections), traffic spreads evenly instead of
    always landing on candidates[0].
    """

    name = "least_connections"

    def __init__(self) -> None:
        self._cursor = 0

    def select(
        self,
        candidates: list[BackendState],
        req_features: dict | None = None,
    ) -> BackendState:
        if not candidates:
            raise ValueError("Cannot route: no healthy backend candidates available")
        min_conns = min(b.active_connections for b in candidates)
        tied = [b for b in candidates if b.active_connections == min_conns]
        chosen = tied[self._cursor % len(tied)]
        self._cursor += 1
        return chosen


class LeastResponseTimeStrategy(RoutingStrategy):
    """
    Pick the healthy backend with the lowest EWMA observed response latency.

    Cold-start handling: any backend with ewma_latency_ms is None (never yet
    observed) is probed first, breaking ties by fewest active connections and
    a rotating cursor. This prevents permanently starving a newly added or
    just-recovered backend.

    Note: this intentionally does NOT combine latency with active_connections
    yet so we can experimentally observe the classic "thundering herd" weakness
    of pure LRT under concurrent bursts.
    """

    name = "least_response_time"

    def __init__(self) -> None:
        self._cursor = 0

    def select(
        self,
        candidates: list[BackendState],
        req_features: dict | None = None,
    ) -> BackendState:
        if not candidates:
            raise ValueError("Cannot route: no healthy backend candidates available")

        # 1. Explore unmeasured healthy backends first.
        unmeasured = [b for b in candidates if b.ewma_latency_ms is None]
        if unmeasured:
            min_conns = min(b.active_connections for b in unmeasured)
            tied = [b for b in unmeasured if b.active_connections == min_conns]
            chosen = tied[self._cursor % len(tied)]
            self._cursor += 1
            return chosen

        # 2. Otherwise pick the lowest EWMA latency (rotating tie-break).
        min_latency = min(b.ewma_latency_ms for b in candidates if b.ewma_latency_ms is not None)
        tied = [b for b in candidates if b.ewma_latency_ms == min_latency]
        chosen = tied[self._cursor % len(tied)]
        self._cursor += 1
        return chosen


STRATEGY_FACTORIES: dict[str, type[RoutingStrategy]] = {
    "round_robin": RoundRobinStrategy,
    "weighted_round_robin": WeightedRoundRobinStrategy,
    "random": RandomStrategy,
    "least_connections": LeastConnectionsStrategy,
    "least_response_time": LeastResponseTimeStrategy,
}


def create_strategy(name: str) -> RoutingStrategy:
    """Instantiate a routing strategy by name."""
    key = name.strip().lower()
    if key not in STRATEGY_FACTORIES:
        valid = ", ".join(sorted(STRATEGY_FACTORIES))
        raise ValueError(f"Unknown strategy {name!r}. Valid options: {valid}")
    return STRATEGY_FACTORIES[key]()
