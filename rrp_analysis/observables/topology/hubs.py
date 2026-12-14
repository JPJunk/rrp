from __future__ import annotations

import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


def _compute_hub_metrics(
    snapshot: Snapshot, w_min: float
) -> tuple[int, float, int, float]:
    """Compute (node_count, avg_degree, max_degree, hub_dominance_ratio)."""
    n_count = len(snapshot.nodes)
    if n_count == 0:
        return 0, 0.0, 0, 0.0

    degrees = np.array(
        [
            sum(1 for w in snapshot.weights.get(i, {}).values() if w > w_min)
            for i in snapshot.nodes
        ],
        dtype=np.int32,
    )

    avg_deg = float(np.mean(degrees))
    max_deg = int(np.max(degrees))
    ratio = float(max_deg / avg_deg) if avg_deg > 0.0 else 0.0

    return n_count, avg_deg, max_deg, ratio

class HubStatistics(BaseObservable):
    """Time-series diagnostics of maximum degree k_max and Hub Dominance ratio k_max / <k>."""

    name = "hub_statistics"
    csv_filename = "hub_stats.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        n_count, avg_deg, max_deg, ratio = _compute_hub_metrics(snapshot, self.w_min)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "nodes": n_count,
                "avg_degree": avg_deg,
                "max_degree": max_deg,
                "hub_ratio": ratio,
            },
        )

class HubScaling(BaseObservable):
    """Finite-size scaling observables of k_max(N) and normalized dominance k_max/<k> vs. N (Fig. 11)."""

    name = "hub_scaling"
    csv_filename = "hub_scaling.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        n_count, avg_deg, max_deg, ratio = _compute_hub_metrics(snapshot, self.w_min)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "node_count": n_count,
                "max_degree": max_deg,
                "avg_degree": avg_deg,
                "hub_ratio": ratio,
            },
        )

