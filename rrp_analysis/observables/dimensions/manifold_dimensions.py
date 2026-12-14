from __future__ import annotations

from collections import deque
import random
import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult

class ManifoldDimensions(BaseObservable):
    """
    Independent geometric dimension diagnostics on the active Spatial Causal Wall graph:
      - d_spectral (d_s): Lazy random-walk return probability scaling P(sigma) ~ sigma^(-d_s / 2)
      - d_hausdorff (d_H): Geodesic ball volume growth scaling B(r) ~ r^(d_H)
    """

    name = "manifold_dimensions"
    csv_filename = "manifold_dimensions.csv"

    def __init__(
        self,
        w_min: float = cfg.MIN_WEIGHT,
        sigma_range: tuple[int, int] = (4, 24),
        hausdorff_samples: int = 120,
        seed: int = cfg.RANDOM_SEED,
    ) -> None:
        self.w_min = w_min
        self.sigma_min, self.sigma_max = sigma_range
        self.hausdorff_samples = hausdorff_samples
        self.rng = random.Random(seed)

    def _build_adjacency(
        self, snapshot: Snapshot
    ) -> tuple[list[int], dict[int, list[int]]]:
        """Extract active unweighted adjacency list over edges with w_ij > w_min."""
        nodes = list(snapshot.nodes)
        node_set = set(nodes)
        adj: dict[int, list[int]] = {u: [] for u in nodes}

        for u in nodes:
            for v, w in snapshot.weights.get(u, {}).items():
                if w > self.w_min and v in node_set and v != u:
                    adj[u].append(v)

        return nodes, adj

    def _compute_spectral_dimension(
        self, nodes: list[int], adj: dict[int, list[int]]
    ) -> float:
        """
        Compute exact spectral dimension d_s = -2 * d(ln P(sigma)) / d(ln sigma)
        using the eigenvalues of the lazy random-walk transition matrix
        M = 0.5 * (I + D^(-1) A) (similar to symmetric normalized matrix).
        """
        n_nodes = len(nodes)
        if n_nodes < 12:
            return float("nan")

        idx_map = {node: idx for idx, node in enumerate(nodes)}
        degrees = np.array([len(adj[u]) for u in nodes], dtype=np.float64)

        # Build symmetric normalized matrix S = 0.5 * (I + D^(-1/2) A D^(-1/2)),
        # whose eigenvalues equal those of the lazy random walk M = 0.5 * (I + D^(-1) A)
        sym_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for u in nodes:
            i = idx_map[u]
            d_i = degrees[i]
            if d_i <= 0.0:
                sym_mat[i, i] = 1.0  # Isolated node stays at itself with probability 1
                continue
            sym_mat[i, i] = 0.5
            inv_sqrt_di = 1.0 / np.sqrt(d_i)
            for v in adj[u]:
                j = idx_map[v]
                d_j = degrees[j]
                if d_j > 0.0:
                    sym_mat[i, j] = 0.5 * inv_sqrt_di / np.sqrt(d_j)

        eigvals = np.linalg.eigvalsh(sym_mat)
        eigvals = np.clip(eigvals, 0.0, 1.0)

        sigmas = np.arange(self.sigma_min, self.sigma_max + 1, dtype=np.float64)
        # Exact return probability P(sigma) = (1/N) sum_k lambda_k^sigma
        return_probs = np.array(
            [float(np.mean(np.power(eigvals, s))) for s in sigmas],
            dtype=np.float64,
        )

        valid = return_probs > 1e-12
        if np.sum(valid) < 4:
            return float("nan")

        log_sigma = np.log(sigmas[valid])
        log_p = np.log(return_probs[valid])
        slope, _ = np.polyfit(log_sigma, log_p, 1)

        return float(max(0.0, -2.0 * slope))

    def _compute_hausdorff_dimension(
        self, nodes: list[int], adj: dict[int, list[int]]
    ) -> tuple[float, float]:
        """
        Compute geodesic ball volume growth B(r) via multi-source BFS and fit
        B(r) ~ r^(d_H) across the unsaturated bulk radius regime.
        Returns (d_hausdorff, mean_graph_diameter_proxy).
        """
        n_nodes = len(nodes)
        if n_nodes < 12:
            return float("nan"), 0.0

        sample_nodes = (
            self.rng.sample(nodes, self.hausdorff_samples)
            if n_nodes > self.hausdorff_samples
            else nodes
        )

        max_r_cap = 15
        volume_profiles: list[np.ndarray] = []
        eccentricities: list[int] = []

        for src in sample_nodes:
            visited = {src: 0}
            queue = deque([src])
            while queue:
                curr = queue.popleft()
                d_curr = visited[curr]
                for nbr in adj[curr]:
                    if nbr not in visited:
                        visited[nbr] = d_curr + 1
                        queue.append(nbr)

            dists = np.fromiter(visited.values(), dtype=np.int32)
            max_dist = int(dists.max()) if dists.size > 0 else 0
            eccentricities.append(max_dist)

            # Cumulative ball volume B(r) for r = 1 .. max_r_cap
            vol_r = np.array(
                [int(np.sum(dists <= r)) for r in range(1, max_r_cap + 1)],
                dtype=np.float64,
            )
            volume_profiles.append(vol_r)

        mean_vol = np.mean(volume_profiles, axis=0)
        mean_ecc = float(np.mean(eccentricities))

        # Fit across unsaturated bulk radii where ball volume < 60% of giant component
        sat_limit = 0.60 * float(mean_vol[-1])
        radii = np.arange(1, max_r_cap + 1, dtype=np.float64)
        valid_mask = (mean_vol > 1.0) & (mean_vol <= sat_limit)

        if np.sum(valid_mask) < 3:
            # Fallback to first 3 hop shells if graph is very compact
            valid_mask = np.zeros_like(radii, dtype=bool)
            valid_mask[:3] = True

        log_r = np.log(radii[valid_mask])
        log_v = np.log(mean_vol[valid_mask])
        slope, _ = np.polyfit(log_r, log_v, 1)

        return float(max(0.0, slope)), mean_ecc

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        nodes, adj = self._build_adjacency(snapshot)
        d_spectral = self._compute_spectral_dimension(nodes, adj)
        d_hausdorff, mean_ecc = self._compute_hausdorff_dimension(nodes, adj)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "num_nodes": len(nodes),
                "d_spectral": d_spectral,
                "d_hausdorff": d_hausdorff,
                "mean_eccentricity": mean_ecc,
            },
        )
