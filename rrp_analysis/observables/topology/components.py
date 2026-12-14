from __future__ import annotations

from collections import deque
import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


def _get_component_sizes(snapshot: Snapshot, w_min: float) -> list[int]:
    """Compute sizes of all connected components over active edges (w_ij > w_min)."""
    visited: set[int] = set()
    component_sizes: list[int] = []
    node_set = set(snapshot.nodes)

    for start in snapshot.nodes:
        if start in visited:
            continue

        queue = deque([start])
        visited.add(start)
        size = 0

        while queue:
            current = queue.popleft()
            size += 1

            for nbr, w_ij in snapshot.weights.get(current, {}).items():
                if w_ij > w_min and nbr in node_set and nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)

        component_sizes.append(size)

    return component_sizes

class ConnectedComponents(BaseObservable):
    """
    Topological fragmentation diagnostics: total connected component count,
    largest (giant) component size, smallest component size, and mean size.
    """

    name = "connected_components"
    csv_filename = "connected_components.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        if not snapshot.nodes:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "components": 0,
                    "largest_component": 0,
                    "smallest_component": 0,
                    "mean_component_size": 0.0,
                },
            )

        component_sizes = _get_component_sizes(snapshot, self.w_min)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "components": len(component_sizes),
                "largest_component": int(max(component_sizes)),
                "smallest_component": int(min(component_sizes)),
                "mean_component_size": float(np.mean(component_sizes)),
            },
        )

class GiantComponentFraction(BaseObservable):
    """Fraction of total network units belonging to the largest connected component."""

    name = "giant_component"
    csv_filename = "giant_component_fraction.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        total_nodes = len(snapshot.nodes)
        if total_nodes == 0:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={"giant_fraction": 0.0},
            )

        component_sizes = _get_component_sizes(snapshot, self.w_min)
        largest = max(component_sizes) if component_sizes else 0

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={"giant_fraction": float(largest / total_nodes)},
        )

