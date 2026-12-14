from __future__ import annotations

from collections import deque
import random
import numpy as np
from scipy.special import gamma as gamma_fn

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult

# Precompute theoretical flat-Minkowski Myrheim-Meyer curve once for fast lookup
D_VALS = np.linspace(1.0, 4.0, 1500)
THEORETICAL_RATIOS = (gamma_fn(D_VALS + 1.0) * gamma_fn(D_VALS / 2.0)) / (
    4.0 * gamma_fn(3.0 * D_VALS / 2.0)
)

def ratio_to_dimension(ratio: float) -> float:
    """Invert the Myrheim-Meyer ratio <S>/<N>^2 -> d_eff via nearest lookup."""
    idx = int(np.argmin(np.abs(ratio - THEORETICAL_RATIOS)))
    return float(D_VALS[idx])

def _compute_living_reachability(
    nodes: list[int],
    weights: dict[int, dict[int, float]],
    w_min: float,
) -> dict[int, set[int]]:
    """Compute all-pairs spatial reachability over active edges (w_ij > w_min) via BFS."""
    reachability: dict[int, set[int]] = {}
    for start_node in nodes:
        visited = {start_node}
        queue = deque([start_node])
        while queue:
            current = queue.popleft()
            for neighbor, weight in weights.get(current, {}).items():
                if weight > w_min and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        reachability[start_node] = visited
    return reachability

def _is_causally_related_living(
    a: tuple[int, int],
    b: tuple[int, int],
    reachability: dict[int, set[int]],
) -> bool:
    """Return True if event a precedes event b under instantaneous active reachability."""
    node_a, n_a = a
    node_b, n_b = b
    if n_a > n_b:
        return False
    if node_a == node_b:
        return n_a < n_b
    return node_b in reachability.get(node_a, set())

def _build_transitive_closure(
    events: list[tuple[int, int]],
    past_sets: dict[tuple[int, int], set[tuple[int, int]]],
) -> dict[tuple[int, int], set[tuple[int, int]]]:
    """Compute unforgotten recursive transitive closure Past*(e) iteratively."""
    closure_cache: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for root in events:
        if root in closure_cache:
            continue

        stack: list[tuple[tuple[int, int], bool]] = [(root, False)]
        visiting: set[tuple[int, int]] = set()

        while stack:
            ev, expanded = stack.pop()
            if ev in closure_cache:
                continue

            if not expanded:
                visiting.add(ev)
                stack.append((ev, True))
                for anc in past_sets.get(ev, set()):
                    if anc != ev and anc not in closure_cache and anc not in visiting:
                        stack.append((anc, False))
            else:
                direct = past_sets.get(ev, set())
                full = set(direct)
                for anc in direct:
                    if anc != ev and anc in closure_cache:
                        full.update(closure_cache[anc])
                closure_cache[ev] = full
                visiting.discard(ev)

    return closure_cache

class MultiScaleDimensions(BaseObservable):
    """
    Evaluates Myrheim-Meyer effective dimensionality across nested observer horizons:
      - d1: Instantaneous active reachability frontier (Living Horizon)
      - d2: Strict causal ancestry ensemble ratio <S> / <N>^2
      - d3: Global event continuum interval-averaged ratio <S / N^2>
      - d4: Recursive transitive closure Past*(e) control estimator
      - delta_d_hg: Horizon gap (d3 - d2)
    """

    name = "multi_scale_dimensions"
    csv_filename = "multi_scale_dimensions.csv"

    def __init__(
        self,
        num_samples: int = cfg.MM_INTERVAL_FULL,
        w_min: float = cfg.MIN_WEIGHT,
        seed: int = cfg.RANDOM_SEED,
    ) -> None:
        self.num_samples = num_samples
        self.w_min = w_min
        self.rng = random.Random(seed)

    def _estimate_d1(self, snapshot: Snapshot) -> float:
        events_list = list(snapshot.event_set)
        if len(events_list) < 100:
            return float("nan")
        if len(events_list) > 2000:
            events_list = events_list[-2000:]

        living_reach = _compute_living_reachability(
            snapshot.nodes, snapshot.weights, self.w_min
        )
        intervals: list[tuple[int, int]] = []

        for _ in range(self.num_samples):
            a = self.rng.choice(events_list)
            possible_b = [
                e
                for e in events_list
                if e != a and _is_causally_related_living(a, e, living_reach)
            ]
            if not possible_b:
                continue

            b = self.rng.choice(possible_b)
            sub_nodes = [
                x
                for x in events_list
                if _is_causally_related_living(a, x, living_reach)
                and _is_causally_related_living(x, b, living_reach)
            ]
            n_count = len(sub_nodes)
            if n_count < 2:
                continue

            s_count = 0
            for idx, x in enumerate(sub_nodes):
                for y in sub_nodes[idx + 1 :]:
                    if _is_causally_related_living(
                        x, y, living_reach
                    ) or _is_causally_related_living(y, x, living_reach):
                        s_count += 1
            intervals.append((n_count, s_count))

        if not intervals:
            return float("nan")

        avg_n = float(np.mean([item[0] for item in intervals]))
        avg_s = float(np.mean([item[1] for item in intervals]))
        if avg_n <= 0.0:
            return float("nan")

        return ratio_to_dimension(avg_s / (avg_n ** 2))

    def _estimate_d2_and_d3(
        self,
        events: list[tuple[int, int]],
        past_sets: dict[tuple[int, int], set[tuple[int, int]]],
    ) -> tuple[float, float]:
        if len(events) < 100:
            return float("nan"), float("nan")

        intervals: list[tuple[int, int]] = []

        for _ in range(self.num_samples):
            a = self.rng.choice(events)
            possible_b = [
                e for e in events if e != a and a in past_sets.get(e, set())
            ]
            if not possible_b:
                continue

            b = self.rng.choice(possible_b)
            b_past = past_sets.get(b, set())
            sub = [x for x in b_past if x != a and a in past_sets.get(x, set())]
            n_count = len(sub)
            if n_count < 2:
                continue

            s_count = 0
            for i in range(n_count):
                x = sub[i]
                x_past = past_sets.get(x, set())
                for j in range(i + 1, n_count):
                    y = sub[j]
                    if x in past_sets.get(y, set()) or y in x_past:
                        s_count += 1
            intervals.append((n_count, s_count))

        if not intervals:
            return float("nan"), float("nan")

        avg_n = float(np.mean([n for n, _ in intervals]))
        avg_s = float(np.mean([s for _, s in intervals]))
        d2 = ratio_to_dimension(avg_s / (avg_n ** 2)) if avg_n > 0.0 else float("nan")

        mean_ratio = float(np.mean([s / (n ** 2) for n, s in intervals]))
        d3 = ratio_to_dimension(mean_ratio)

        return d2, d3

    def _estimate_d4(
        self,
        events: list[tuple[int, int]],
        past_sets: dict[tuple[int, int], set[tuple[int, int]]],
    ) -> float:
        if len(events) < 100:
            return float("nan")

        closure_sets = _build_transitive_closure(events, past_sets)
        intervals: list[tuple[int, int]] = []

        for _ in range(self.num_samples):
            a = self.rng.choice(events)
            possible_b = [
                e for e in events if e != a and a in closure_sets.get(e, set())
            ]
            if not possible_b:
                continue

            b = self.rng.choice(possible_b)
            b_closure = closure_sets.get(b, set())
            sub = [x for x in b_closure if x != a and a in closure_sets.get(x, set())]
            n_count = len(sub)
            if n_count < 2:
                continue

            s_count = 0
            for i in range(n_count):
                x = sub[i]
                x_closure = closure_sets.get(x, set())
                for j in range(i + 1, n_count):
                    y = sub[j]
                    if x in closure_sets.get(y, set()) or y in x_closure:
                        s_count += 1
            intervals.append((n_count, s_count))

        if not intervals:
            return float("nan")

        avg_n = float(np.mean([n for n, _ in intervals]))
        avg_s = float(np.mean([s for _, s in intervals]))
        if avg_n <= 0.0:
            return float("nan")

        return ratio_to_dimension(avg_s / (avg_n ** 2))

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        events = list(snapshot.event_set)
        past_sets: dict[tuple[int, int], set[tuple[int, int]]] = {
            e: set(p.keys()) if isinstance(p, dict) else set(p)
            for e, p in snapshot.causal_past.items()
        }

        d1 = self._estimate_d1(snapshot)
        d2, d3 = self._estimate_d2_and_d3(events, past_sets)
        d4 = self._estimate_d4(events, past_sets)
        delta_d = (
            float(d3 - d2)
            if not (np.isnan(d2) or np.isnan(d3))
            else float("nan")
        )

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "num_nodes": snapshot.node_count,
                "d1": d1,
                "d2": d2,
                "d3": d3,
                "d4": d4,
                "delta_d_hg": delta_d,
            },
        )

