from __future__ import annotations

import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


def _kernel_alignment(state_i: float | np.ndarray, state_j: float | np.ndarray) -> float:
    """
    Evaluate localized interaction kernel l(x_i, x_j):
    - cos(x_i - x_j) for scalar phase variables x_i in [0, 2*pi) (Eq. 9)
    - dot(q_i, q_j) for multi-dimensional vector embeddings
    """
    if np.ndim(state_i) == 0 and np.ndim(state_j) == 0:
        return float(np.cos(float(state_i) - float(state_j)))
    return float(np.dot(state_i, state_j))

class RelationalLoad(BaseObservable):
    """
    Local Relational Load L_i^(n_i) = sum_{j in I(i, n_i)} w_ij * l(x_i^(n_i), x_j^(m))
    measured across each unit's active Spatial Causal Wall (Eq. 9, Fig. 13).
    """

    name = "relational_load"
    csv_filename = "relational_load.csv"

    def __init__(self, w_min: float = cfg.MIN_WEIGHT) -> None:
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        nodes = snapshot.nodes
        weights = snapshot.weights
        states = getattr(snapshot, "states", getattr(snapshot, "node_states", {}))
        counters = getattr(
            snapshot, "counters", getattr(snapshot, "current_node_counters", {})
        )
        past = getattr(snapshot, "causal_past", {})

        if not nodes or not states:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "avg_load": 0.0,
                    "max_load": 0.0,
                    "min_load": 0.0,
                    "load_std": 0.0,
                    "load_variance": 0.0,
                    "total_load": 0.0,
                },
            )

        loads: list[float] = []

        for i in nodes:
            node_weights = weights.get(i, {})
            if not node_weights:
                loads.append(0.0)
                continue

            # Retrieve unit i's latest internal state x_i^(n_i)
            state_dict_i = states.get(i, {})
            if isinstance(state_dict_i, dict):
                n_i = counters.get(i, max(state_dict_i.keys()) if state_dict_i else 0)
                x_i = state_dict_i.get(n_i)
            else:
                n_i = 0
                x_i = state_dict_i

            if x_i is None:
                loads.append(0.0)
                continue

            # Map each neighbor j to the latest update index m causally visible in Past(i, n_i)
            past_events = past.get((i, n_i), set())
            if isinstance(past_events, dict):
                past_events = past_events.keys()

            latest_visible_m: dict[int, int] = {}
            for node_id, m_step in past_events:
                if node_id not in latest_visible_m or m_step > latest_visible_m[node_id]:
                    latest_visible_m[node_id] = m_step

            load_i = 0.0
            for j, w_ij in node_weights.items():
                if w_ij <= self.w_min:
                    continue

                state_dict_j = states.get(j, {})
                if isinstance(state_dict_j, dict):
                    m = latest_visible_m.get(j, 0)
                    x_j = state_dict_j.get(m)
                    if x_j is None and state_dict_j:
                        x_j = state_dict_j[max(state_dict_j.keys())]
                else:
                    x_j = state_dict_j

                if x_j is not None:
                    load_i += w_ij * _kernel_alignment(x_i, x_j)

            loads.append(load_i)

        loads_arr = np.array(loads, dtype=np.float64)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "avg_load": float(np.mean(loads_arr)),
                "max_load": float(np.max(loads_arr)),
                "min_load": float(np.min(loads_arr)),
                "load_std": float(np.std(loads_arr)),
                "load_variance": float(np.var(loads_arr)),
                "total_load": float(np.sum(loads_arr)),
            },
        )

