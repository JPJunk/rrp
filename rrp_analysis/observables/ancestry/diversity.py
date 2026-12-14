from __future__ import annotations

import random
import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


def _get_past_set(past: dict, event: tuple[int, int]) -> set[tuple[int, int]]:
    """Extract the causal past ledger of an event as a set of (node_id, step) tuples."""
    entry = past.get(event, {})
    if isinstance(entry, dict):
        return set(entry.keys())
    return set(entry)

class AncestralDiversity(BaseObservable):
    """Global Pairwise Ancestral Diversity H_pair = 1 - Jaccard(Past_i, Past_j) across random event pairs."""

    name = "ancestral_diversity"
    csv_filename = "ancestral_diversity.csv"

    def __init__(self, num_samples: int = 500, seed: int = cfg.RANDOM_SEED) -> None:
        self.num_samples = num_samples
        self.rng = random.Random(seed)

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        events = list(snapshot.event_set)
        past = snapshot.causal_past

        if len(events) < 2:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "H_pair_mean": 0.0,
                    "H_pair_std": 0.0,
                    "num_samples": 0,
                },
            )

        past_sets = {e: _get_past_set(past, e) for e in events}
        max_pairs = len(events) * (len(events) - 1) // 2
        actual_samples = min(self.num_samples, max_pairs)

        distances = []
        for _ in range(actual_samples):
            e1, e2 = self.rng.sample(events, 2)
            set1 = past_sets[e1]
            set2 = past_sets[e2]

            union_len = len(set1 | set2)
            if union_len == 0:
                distances.append(0.0)
            else:
                jaccard_sim = len(set1 & set2) / union_len
                distances.append(1.0 - jaccard_sim)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "H_pair_mean": float(np.mean(distances)),
                "H_pair_std": float(np.std(distances)),
                "num_samples": actual_samples,
            },
        )

class HistoryMixing(BaseObservable):
    """Localized Jaccard history overlap across active Spatial Causal Wall neighbors (w_ij > w_min)."""

    name = "history_mixing"
    csv_filename = "history_mixing.csv"

    def __init__(self, samples: int = 500, seed: int = cfg.RANDOM_SEED) -> None:
        self.samples = samples
        self.rng = random.Random(seed)

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        past = snapshot.causal_past

        # Identify the latest recorded event (i, max_n_i) for each active node i
        latest_event: dict[int, tuple[int, int]] = {}
        for node_id, n_i in snapshot.event_set:
            if node_id not in latest_event or n_i > latest_event[node_id][1]:
                latest_event[node_id] = (node_id, n_i)

        # Collect all active directed edges (i, j) where w_ij > MIN_WEIGHT
        active_edges: list[tuple[int, int]] = []
        for i, neighbors in snapshot.weights.items():
            if i not in latest_event:
                continue
            for j, w_ij in neighbors.items():
                if i < j and w_ij > cfg.MIN_WEIGHT and j in latest_event:
                    active_edges.append((i, j))

        if not active_edges:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={"mixing_mean": 0.0, "mixing_std": 0.0},
            )

        # Sample active neighbor pairs (or evaluate all if fewer than self.samples)
        sampled_edges = (
            self.rng.sample(active_edges, self.samples)
            if len(active_edges) > self.samples
            else active_edges
        )

        overlaps = []
        for i, j in sampled_edges:
            p1 = _get_past_set(past, latest_event[i])
            p2 = _get_past_set(past, latest_event[j])

            union_len = len(p1 | p2)
            if union_len == 0:
                overlaps.append(0.0)
            else:
                overlaps.append(len(p1 & p2) / union_len)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mixing_mean": float(np.mean(overlaps)),
                "mixing_std": float(np.std(overlaps)),
            },
        )
