from __future__ import annotations

import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


class HorizonSize(BaseObservable):
    """
    Distribution of local Causal Horizon Size H_i = |Past(i, n_i)| across all
    recorded events in the causal ledger.
    """

    name = "horizon_size"
    csv_filename = "horizon_size.csv"

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        sizes = [len(history) for history in snapshot.causal_past.values()]
        if not sizes:
            sizes = [0]

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_horizon": float(np.mean(sizes)),
                "max_horizon": int(np.max(sizes)),
                "std_horizon": float(np.std(sizes)),
            },
        )

class HorizonGradient(BaseObservable):
    """
    Spatial Causal Horizon Gradient |Delta H_ij| = |H(i, n_i) - H(j, n_j)|
    measured across active Spatial Causal Wall edges (w_ij > w_min).
    """

    name = "horizon_gradient"
    csv_filename = "horizon_gradient.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        nodes = snapshot.nodes
        weights = snapshot.weights
        past = snapshot.causal_past

        if not nodes or not past:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "mean_gradient": 0.0,
                    "max_gradient": 0.0,
                    "std_gradient": 0.0,
                },
            )

        # Derive each node's latest asynchronous update index n_i from event_set
        latest_n: dict[int, int] = {}
        for node_id, n_i in snapshot.event_set:
            if node_id not in latest_n or n_i > latest_n[node_id]:
                latest_n[node_id] = n_i

        # 1. Current active horizon size H(i, n_i) for each node i
        node_horizons: dict[int, int] = {}
        for i in nodes:
            n_i = latest_n.get(i, 0)
            history = past.get((i, n_i), {})
            node_horizons[i] = len(history)

        # 2. Local spatial gradients |H(i) - H(j)| across active undirected edges
        gradients: list[int] = []
        for i in nodes:
            h_i = node_horizons[i]
            for j, w_ij in weights.get(i, {}).items():
                if i < j and w_ij > self.w_min and j in node_horizons:
                    gradients.append(abs(h_i - node_horizons[j]))

        if not gradients:
            gradients = [0]

        grad_arr = np.array(gradients, dtype=np.float64)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_gradient": float(np.mean(grad_arr)),
                "max_gradient": float(np.max(grad_arr)),
                "std_gradient": float(np.std(grad_arr)),
            },
        )

class MeanAncestryDepth(BaseObservable):
    """
    Temporal reach (Causal Ancestry Depth Delta n) of retained historical links,
    measured as max(0, n_i - min_{(j, n_j) in Past(i, n_i)} n_j).
    """

    name = "ancestry_depth"
    csv_filename = "ancestry_depth.csv"

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        past = snapshot.causal_past
        depths: list[int] = []

        for event, history in past.items():
            if not history:
                depths.append(0)
                continue

            _, current_n = event
            oldest_n = min(past_n for (_, past_n) in history)
            depths.append(max(0, current_n - oldest_n))

        if not depths:
            depths = [0]

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_depth": float(np.mean(depths)),
                "max_depth": int(np.max(depths)),
                "std_depth": float(np.std(depths)),
            },
        )

