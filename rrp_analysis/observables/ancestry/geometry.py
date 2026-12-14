from __future__ import annotations

from collections import defaultdict
import random
import networkx as nx
import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


def _compute_global_chain_antichain_counts(
    snapshot: Snapshot,
) -> tuple[list[int], list[int]]:
    """
    Compute global remembered past size |Past(e)| and global incomparable
    (space-like separated) event count for every event e in O(|E|) time.
    """
    events = list(snapshot.event_set)
    past = snapshot.causal_past
    total_events = len(events)

    future_counts: dict[tuple[int, int], int] = defaultdict(int)
    past_lengths: dict[tuple[int, int], int] = {}

    for e in events:
        p_e = past.get(e, {})
        past_lengths[e] = len(p_e)
        for anc in p_e:
            if anc != e:
                future_counts[anc] += 1

    chain_sizes: list[int] = []
    antichain_sizes: list[int] = []

    for e in events:
        c_len = past_lengths[e]
        f_len = future_counts[e]
        unrelated = max(0, (total_events - 1) - c_len - f_len)
        chain_sizes.append(c_len)
        antichain_sizes.append(unrelated)

    return chain_sizes, antichain_sizes

class ChainAntichain(BaseObservable):
    """Global remembered past volume |Past(e)| and global incomparable event counts."""

    name = "chain_antichain"
    csv_filename = "chain_antichain.csv"

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        if snapshot.event_count < 2:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "mean_chain": 0.0,
                    "max_chain": 0,
                    "std_chain": 0.0,
                    "mean_antichain": 0.0,
                    "max_antichain": 0,
                    "std_antichain": 0.0,
                },
            )

        chain_sizes, antichain_sizes = _compute_global_chain_antichain_counts(snapshot)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_chain": float(np.mean(chain_sizes)),
                "max_chain": int(np.max(chain_sizes)),
                "std_chain": float(np.std(chain_sizes)),
                "mean_antichain": float(np.mean(antichain_sizes)),
                "max_antichain": int(np.max(antichain_sizes)),
                "std_antichain": float(np.std(antichain_sizes)),
            },
        )

class ChainAntichainRatio(BaseObservable):
    """Ratio of global incomparable event count to remembered past volume."""

    name = "chain_antichain_ratio"
    csv_filename = "chain_antichain_ratio.csv"

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        if snapshot.event_count < 2:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "mean_chain": 0.0,
                    "mean_antichain": 0.0,
                    "R_CA": 0.0,
                    "std_chain": 0.0,
                    "std_antichain": 0.0,
                },
            )

        chain_sizes, antichain_sizes = _compute_global_chain_antichain_counts(snapshot)
        mean_chain = float(np.mean(chain_sizes))
        mean_antichain = float(np.mean(antichain_sizes))
        ratio = (mean_antichain / mean_chain) if mean_chain > 0 else 0.0

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_chain": mean_chain,
                "mean_antichain": mean_antichain,
                "R_CA": ratio,
                "std_chain": float(np.std(chain_sizes)),
                "std_antichain": float(np.std(antichain_sizes)),
            },
        )

class ChainAntichainStats(BaseObservable):
    """
    Internal geometry of observer-bounded causal diamonds I(a, b) = {x | a < x < b}:
    longest sequential chain C (time-like depth), maximum antichain A (space-like
    breadth via Dilworth's decomposition), and aspect ratio R_CA = <A> / <C>.
    """

    name = "chain_antichain_stats"
    csv_filename = "chain_antichain_stats.csv"

    def __init__(self, num_diamonds: int = 150, seed: int = cfg.RANDOM_SEED) -> None:
        self.num_diamonds = num_diamonds
        self.rng = random.Random(seed)

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        events = list(snapshot.event_set)
        past = snapshot.causal_past

        empty_values = {
            "mean_chain": 0.0,
            "max_chain": 0,
            "std_chain": 0.0,
            "mean_antichain": 0.0,
            "max_antichain": 0,
            "std_antichain": 0.0,
            "R_CA": 0.0,
        }

        if len(events) < 20:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values=empty_values,
            )

        past_sets = {
            e: set(p.keys()) if isinstance(p, dict) else set(p)
            for e, p in past.items()
        }

        chains: list[int] = []
        antichains: list[int] = []

        for _ in range(self.num_diamonds):
            b = self.rng.choice(events)
            b_past = [anc for anc in past_sets.get(b, set()) if anc != b]
            if len(b_past) < 3:
                continue

            a = self.rng.choice(b_past)
            # Strict open causal interval I(a, b) = {x | a < x < b}
            diamond = [
                x for x in b_past
                if x != a and a in past_sets.get(x, set())
            ]
            if len(diamond) < 2:
                continue

            # Build DAG of strict causal order inside the diamond
            dag = nx.DiGraph()
            dag.add_nodes_from(diamond)
            for i, x in enumerate(diamond):
                x_past = past_sets.get(x, set())
                for y in diamond[i + 1 :]:
                    if x in past_sets.get(y, set()):
                        dag.add_edge(x, y)
                    elif y in x_past:
                        dag.add_edge(y, x)

            # 1. Longest chain (time-like duration inside diamond)
            longest_path_len = nx.dag_longest_path_length(dag) + 1
            chains.append(longest_path_len)

            # 2. Maximum antichain (space-like width via Dilworth's theorem)
            tc = nx.transitive_closure(dag)
            bipartite_graph = nx.Graph()
            left_nodes = [(u, "L") for u in diamond]
            right_nodes = [(u, "R") for u in diamond]
            bipartite_graph.add_nodes_from(left_nodes, bipartite=0)
            bipartite_graph.add_nodes_from(right_nodes, bipartite=1)
            for u, v in tc.edges():
                bipartite_graph.add_edge((u, "L"), (v, "R"))

            matching = nx.bipartite.maximum_matching(
                bipartite_graph, top_nodes=left_nodes
            )
            max_matching_size = len(matching) // 2
            max_antichain_size = len(diamond) - max_matching_size
            antichains.append(max_antichain_size)

        if not chains:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values=empty_values,
            )

        mean_c = float(np.mean(chains))
        mean_a = float(np.mean(antichains))
        r_ca = float(mean_a / mean_c) if mean_c > 0 else 0.0

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_chain": mean_c,
                "max_chain": int(np.max(chains)),
                "std_chain": float(np.std(chains)),
                "mean_antichain": mean_a,
                "max_antichain": int(np.max(antichains)),
                "std_antichain": float(np.std(antichains)),
                "R_CA": r_ca,
            },
        )

class MemoryMergerStats(BaseObservable):
    """
    Distribution of remembered causal history size M(e) = |Past(e)| and
    independent ancestor node count (causal branches) per event.
    """

    name = "memory_merger_stats"
    csv_filename = "memory_merger_stats.csv"

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        past = snapshot.causal_past
        events = list(snapshot.event_set)

        if not events:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "mean_memory_size": 0.0,
                    "max_memory_size": 0,
                    "p95_memory_size": 0.0,
                    "mean_branch_count": 0.0,
                    "max_branch_count": 0,
                    "merger_fraction": 0.0,
                },
            )

        mem_sizes = []
        branch_counts = []

        for e in events:
            hist = past.get(e, {})
            keys = hist.keys() if isinstance(hist, dict) else hist
            mem_sizes.append(len(keys))
            distinct_nodes = len({node_id for (node_id, _) in keys})
            branch_counts.append(distinct_nodes)

        mem_arr = np.array(mem_sizes, dtype=np.int32)
        branch_arr = np.array(branch_counts, dtype=np.int32)

        # Fraction of events integrating >= 5 distinct ancestor nodes
        merger_frac = float(np.mean(branch_arr >= 5))

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_memory_size": float(np.mean(mem_arr)),
                "max_memory_size": int(np.max(mem_arr)),
                "p95_memory_size": float(np.percentile(mem_arr, 95)),
                "mean_branch_count": float(np.mean(branch_arr)),
                "max_branch_count": int(np.max(branch_arr)),
                "merger_fraction": merger_frac,
            },
        )

