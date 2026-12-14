from __future__ import annotations

import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


def _compute_active_degrees(snapshot: Snapshot, w_min: float) -> np.ndarray:
    """Compute active node degree k_i = |{j | w_ij > w_min}| for all units in snapshot."""
    return np.array(
        [
            sum(1 for w in snapshot.weights.get(i, {}).values() if w > w_min)
            for i in snapshot.nodes
        ],
        dtype=np.int32,
    )

class DegreeStatistics(BaseObservable):
    """
    Macroscopic connectivity diagnostics: node count N, active undirected edge count,
    mean degree <k>, max/min degree, standard deviation, and degree variance sigma^2 (Fig. 7).
    """

    name = "degree_statistics"
    csv_filename = "degree_stats.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        degrees = _compute_active_degrees(snapshot, self.w_min)

        if degrees.size == 0:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "nodes": 0,
                    "edges": 0,
                    "avg_degree": 0.0,
                    "max_degree": 0,
                    "min_degree": 0,
                    "degree_std": 0.0,
                    "degree_variance": 0.0,
                },
            )

        edge_count = int(np.sum(degrees) // 2)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "nodes": int(degrees.size),
                "edges": edge_count,
                "avg_degree": float(np.mean(degrees)),
                "max_degree": int(np.max(degrees)),
                "min_degree": int(np.min(degrees)),
                "degree_std": float(np.std(degrees)),
                "degree_variance": float(np.var(degrees)),
            },
        )

class DegreeDistribution(BaseObservable):
    """Full list of active node degrees k_i at each sampled snapshot."""

    name = "degree_distribution"
    csv_filename = "degree_distribution.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        degrees = _compute_active_degrees(snapshot, self.w_min)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={"degree_values": degrees.tolist()},
        )

