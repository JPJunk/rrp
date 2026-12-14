"""
Relational Reaction Network (RRN) — Reference Implementation (Version 1)

Simulates the Relational Reaction Principle (RRP): an asynchronous, background-free
dynamical network of relational units interacting under finite information accessibility.

Core Mechanisms:
  - Spatial Causal Walls: Units only interact across active links (w_ij > w_min) and
    read neighbor states exclusively through their recorded causal past ledgers.
  - Metrical Thermostat: High relational load L_i slows local clock rates
    (R_i = [1 + max(0, L_i)]^-1) and stretches effective inter-update intervals
    (Delta_tau_i = 1 / R_i = 1 + max(0, L_i)), throttling dense, phase-aligned hubs.
  - Temporal Causal Walls: Historical ledger weights decay exponentially with
    dilated proper time (exp(-gamma_decay * Delta_tau_i)) and prune below S_min.
  - Boundary Proliferation: Low-tension units (L_i < L_crit) nucleate new units
    into the evolving relational graph.
"""

import os
import pickle
import random
import numpy as np


class RelationalReactionNetwork_Version1:
    """
    Discrete relational network implementing asynchronous local state updates,
    Hebbian/homeostatic weight adaptation, causal past attenuation, and node creation.
    """

    def __init__(
        self,
        num_nodes: int = 64,
        w_min: float = 0.1,
        L_crit: float = 0.0025,
        w_new: float = 0.33,
        gamma_decay: float = 0.45,
    ) -> None:
        self.w_min = w_min              # Pruning threshold below which links are removed
        self.L_crit = L_crit            # Critical load threshold below which a new unit nucleates
        self.w_new = w_new              # Initial coupling weight assigned to newly formed links
        self.gamma_decay = gamma_decay  # Exponential attenuation rate for causal memory decay

        # Active set of unit IDs (1..num_nodes) and counter for newly created units
        self.V = list(range(1, num_nodes + 1))
        self.next_node_id = num_nodes + 1

        # Local asynchronous update counter n_i for each unit i
        self.n = {i: 0 for i in self.V}

        # True local state history: initialize each unit's phase at local tick n_i = 0
        self.x = {i: {0: random.uniform(0, 2 * np.pi)} for i in self.V}

        # Initialize 3D periodic cubic lattice (4x4x4 torus for num_nodes = 64)
        self.w = {i: {} for i in self.V}
        side = int(round(len(self.V) ** (1.0 / 3.0)))
        for idx, i in enumerate(self.V):
            z = idx // (side * side)
            rem = idx % (side * side)
            y = rem // side
            x = rem % side

            u = self.V[z * (side * side) + ((y - 1) % side) * side + x]
            d = self.V[z * (side * side) + ((y + 1) % side) * side + x]
            l = self.V[z * (side * side) + y * side + ((x - 1) % side)]
            r = self.V[z * (side * side) + y * side + ((x + 1) % side)]
            f = self.V[((z - 1) % side) * (side * side) + y * side + x]
            b = self.V[((z + 1) % side) * (side * side) + y * side + x]

            for neighbor in [u, d, l, r, f, b]:
                if neighbor != i:
                    self.w[i][neighbor] = self.w_new

        # Global set of realized relational events E = {(i, n_i)}
        self.E = set()

        # Causal past ledger: maps event (i, n_i) -> {(j, m): causal_weight}
        self.Past = {}
        for i in self.V:
            self.Past[(i, 0)] = {}

    def ell(self, xi: float, xj: float | None) -> float:
        """
        Local alignment kernel l(x_i, x_j) = cos(x_i - x_j).
        Returns +1 for identical phases, 0 for orthogonal phases, and -1 for anti-aligned phases.
        """
        if xj is None:
            return 0.0
        return np.cos(xi - xj)

    def f(self, L: float) -> float:
        """
        Metrical thermostat update-rate function R(L) = 1 / (1 + max(0, L)).
        Equals 1 when L <= 0 and throttles smoothly toward 0 under high positive load.
        """
        return 1.0 / (1.0 + max(0.0, L))

    def get_n_j_max(self, i: int, n_i: int, j: int) -> int:
        """
        Return the latest local tick index m of unit j that is causally visible
        inside unit i's past ledger Past(i, n_i). Returns 0 if j is not visible.
        """
        past_events = self.Past.get((i, n_i), {})
        j_events = [m for (node, m) in past_events.keys() if node == j]
        if not j_events:
            return 0
        return max(j_events)

    def Phi_i(
        self,
        xi: float,
        visible_states: dict[int, float],
        weights: dict[int, float],
    ) -> float:
        """
        Phase-coupling state transition operator Phi_i:
        updates x_i mod 2*pi via weighted Kuramoto-like sinusoidal phase pull from visible neighbors.
        """
        if not visible_states:
            return xi
        shift = 0.0
        for j, xj in visible_states.items():
            shift += weights[j] * np.sin(xj - xi)
        return (xi + 0.1 * shift) % (2 * np.pi)

    def Psi_ij(self, w_ij: float, xi: float, xj: float | None, L_i: float) -> float:
        """
        Hebbian-homeostatic edge weight update operator Psi_ij:
        reinforces aligned links (C1 = 0.05 * cos(x_i - x_j)) while applying
        load-dependent homeostatic damping (C2 = 0.02 * L_i).
        """
        if xj is None:
            return w_ij
        C1 = 0.05 * np.cos(xi - xj)
        C2 = 0.02 * L_i
        return w_ij + (C1 - C2)

    def step(self) -> tuple[int, int]:
        """
        Execute one asynchronous relational update step:
          1. Select a random active unit i and gather causally visible neighbor states.
          2. Compute local relational load L_i, dilated proper-time interval Delta_tau_i,
             and proposed state x_i_new.
          3. Symmetrically update active edge weights w_ij and prune links below w_min.
          4. Commit new event (i, new_n_i) and construct its decayed causal past ledger.
          5. Nucleate a new unit k if local load falls below L_crit.
        """
        # Select one active unit uniformly at random for asynchronous update
        i = random.choice(self.V)
        n_i = self.n[i]

        # Retrieve unit i's current phase from its local history
        x_i_current = self.x[i][n_i]

        # Gather states of active neighbors that are causally visible in Past(i, n_i)
        visible_states = {}
        for j in list(self.w[i].keys()):
            if self.w[i][j] > self.w_min:
                m = self.get_n_j_max(i, n_i, j)

                # Strict causality guard: allow reading tick 0 only for initial lattice units (j <= 64).
                # Newly nucleated units (j > 64) at m == 0 have not yet formed a causal path.
                if m == 0 and j > 64:
                    continue

                visible_states[j] = self.x[j][m]

        # Compute local relational load L_i, proper-time dilation Delta_tau_i, and new phase x_i_new
        L_i = sum(
            self.w[i][j] * self.ell(x_i_current, visible_states.get(j))
            for j in visible_states
        )
        delta_tau_i = 1.0 / self.f(L_i)

        weights_i = {j: self.w[i][j] for j in visible_states}
        x_i_new = self.Phi_i(x_i_current, visible_states, weights_i)

        # Update active links symmetrically; prune links that fall below w_min
        w_updates = {}
        for j in list(self.w[i].keys()):
            if self.w[i][j] > self.w_min:
                w_ij_new = self.Psi_ij(
                    self.w[i][j], x_i_current, visible_states.get(j), L_i
                )
                if w_ij_new < self.w_min:
                    if j in self.w[i]:
                        del self.w[i][j]
                    if i in self.w[j]:
                        del self.w[j][i]
                else:
                    w_updates[j] = w_ij_new

        for j, new_w in w_updates.items():
            self.w[i][j] = new_w
            self.w[j][i] = new_w

        # Advance unit i's local clock and record the new relational event
        self.n[i] += 1
        new_n_i = self.n[i]
        self.x[i][new_n_i] = x_i_new

        current_event = (i, new_n_i)
        self.E.add(current_event)

        # Construct the new event's causal past ledger with proper-time dilated exponential decay
        current_past = {}
        S_min = 0.01  # Lower cutoff below which attenuated causal links are forgotten
        decay_factor = np.exp(-self.gamma_decay * delta_tau_i)

        # Carry forward unit i's own previous event and its attenuated past
        if new_n_i > 1:
            prev_event = (i, new_n_i - 1)
            current_past[prev_event] = 1.0
            for old_event, old_weight in self.Past.get(prev_event, {}).items():
                new_weight = old_weight * decay_factor
                if new_weight >= S_min:
                    current_past[old_event] = current_past.get(old_event, 0.0) + new_weight

        # Merge visible neighbors' latest events and their attenuated pasts
        for j in visible_states:
            m_idx = self.get_n_j_max(i, new_n_i - 1, j)
            if m_idx > 0:
                neighbor_event = (j, m_idx)
                current_past[neighbor_event] = 1.0
                for old_event, old_weight in self.Past.get(neighbor_event, {}).items():
                    new_weight = old_weight * decay_factor
                    if new_weight >= S_min:
                        current_past[old_event] = (
                            current_past.get(old_event, 0.0) + new_weight
                        )

        # Cap accumulated causal weights at 1.0 and store ledger
        for ev in current_past:
            if current_past[ev] > 1.0:
                current_past[ev] = 1.0
        self.Past[current_event] = current_past

        # Proliferate a new unit k when local relational load falls below L_crit
        if L_i < self.L_crit:
            k = self.next_node_id
            self.next_node_id += 1
            self.V.append(k)

            self.n[k] = 0
            self.x[k] = {0: random.uniform(0, 2 * np.pi)}
            self.w[k] = {}

            # Establish symmetric initial link between parent i and new unit k
            self.w[i][k] = self.w_new
            self.w[k][i] = self.w_new

            # Seed new unit k's initial causal past with parent i's ledger and current event
            self.Past[(k, 0)] = dict(self.Past.get((i, new_n_i), {}))
            self.Past[(k, 0)][(i, new_n_i)] = 1.0

            # Wire new unit k to up to 3 randomly chosen active neighbors of i
            active_neighbors = [
                j for j in self.w[i].keys() if self.w[i][j] > self.w_min and j != k
            ]
            num_to_connect = min(len(active_neighbors), 3)
            if num_to_connect > 0:
                chosen_neighbors = random.sample(active_neighbors, num_to_connect)
                for j in chosen_neighbors:
                    self.w[j][k] = self.w_new
                    self.w[k][j] = self.w_new
                    m_neighbor = self.get_n_j_max(i, new_n_i, j)
                    if m_neighbor > 0:
                        self.Past[(k, 0)][(j, m_neighbor)] = 1.0

        return i, new_n_i


import argparse
import csv
from pathlib import Path
import sys

# Ensure rrp_analysis modules are importable from the simulation directory
ANALYSIS_DIR = Path(__file__).resolve().parent / "rrp_analysis"
if ANALYSIS_DIR.exists() and str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from rrp_analysis.loader.snapshot import Snapshot
from rrp_analysis.observables.ancestry.diversity import AncestralDiversity
from rrp_analysis.observables.ancestry.horizons import MeanAncestryDepth
from rrp_analysis.observables.dimensions.myrheim_meyer import MultiScaleDimensions

from concurrent.futures import ProcessPoolExecutor, as_completed


def build_snapshot_from_net(net: RelationalReactionNetwork_Version1, step: int) -> Snapshot:
    """Wrap live simulation state into an immutable Snapshot for in-memory observable evaluation."""
    return Snapshot(
        step=step,
        nodes=list(net.V),
        weights=net.w,
        states=net.x,
        event_set=set(net.E),
        causal_past=net.Past,
        metadata={"current_node_counters": net.n},
    )

def run_single_simulation(
    output_dir: str = "./rrp_analysis/rrp_raw_steps",
    max_steps: int = 25000,
) -> None:
    """Run benchmark single-trajectory simulation and serialize every step to disk."""
    print("=== STARTING RRP BENCHMARK SIMULATION RUN ===")
    net = RelationalReactionNetwork_Version1(
        num_nodes=64,
        w_min=0.0999,
        L_crit=0.0,
        w_new=0.1333,
        gamma_decay=0.9666,
    )

    os.makedirs(output_dir, exist_ok=True)
    print(f"Running asynchronous dynamics and saving every step to '{output_dir}'...")

    for step in range(1, max_steps + 1):
        net.step()

        step_data = {
            "step": step,
            "nodes_count": len(net.V),
            "nodes_list": list(net.V),
            "current_node_counters": dict(net.n),
            "weights_matrix": {node: dict(net.w[node]) for node in net.V},
            "node_states": {node: dict(net.x[node]) for node in net.V},
            "event_set": list(net.E),
            "causal_past": {ev: dict(past_dict) for ev, past_dict in net.Past.items()},
        }

        file_path = os.path.join(output_dir, f"rrp_step_{step:05d}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(step_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        if step % 100 == 0:
            print(
                f"  Saved step {step}/{max_steps} | "
                f"Nodes: {len(net.V)} | Events: {len(net.E)}"
            )

    print(f"\nDone! All {max_steps} steps saved successfully to '{output_dir}'.")


def _run_single_sweep_trajectory(
    task: tuple[int, float, float, float, int, int, int, int, int]
) -> tuple[str, int, list[list]]:
    """
    Worker function executed in a separate process for one (configuration, run) pair.
    Returns (config_tag, run_id, rows) to be written safely by the main process.
    """
    (
        config_idx,
        w_new,
        l_crit,
        gamma_decay,
        run,
        max_steps,
        log_start_step,
        log_interval,
        mm_samples,
    ) = task

    # Unique deterministic seed per (configuration, run) so parallel workers diverge properly
    worker_seed = 42 + config_idx * 100 + run
    random.seed(worker_seed)
    np.random.seed(worker_seed)

    dim_obs = MultiScaleDimensions(num_samples=mm_samples, w_min=0.0999, seed=worker_seed)
    depth_obs = MeanAncestryDepth()
    div_obs = AncestralDiversity(num_samples=mm_samples, seed=worker_seed)

    net = RelationalReactionNetwork_Version1(
        num_nodes=64,
        w_min=0.0999,
        L_crit=l_crit,
        w_new=w_new,
        gamma_decay=gamma_decay,
    )

    rows: list[list] = []
    for step in range(1, max_steps + 1):
        net.step()

        if step >= log_start_step and step % log_interval == 0:
            snap = build_snapshot_from_net(net, step)
            dim_res = dim_obs.measure(snap).values
            depth_res = depth_obs.measure(snap).values
            div_res = div_obs.measure(snap).values

            d1 = None if np.isnan(dim_res["d1"]) else float(dim_res["d1"])
            d2 = None if np.isnan(dim_res["d2"]) else float(dim_res["d2"])
            d3 = None if np.isnan(dim_res["d3"]) else float(dim_res["d3"])
            d4 = None if np.isnan(dim_res["d4"]) else float(dim_res["d4"])
            delta_d_hg = (
                None if np.isnan(dim_res["delta_d_hg"]) else float(dim_res["delta_d_hg"])
            )

            rows.append([
                w_new,
                l_crit,
                gamma_decay,
                run,
                step,
                len(net.V),
                d1,
                d2,
                d3,
                d4,
                delta_d_hg,
                float(depth_res["mean_depth"]),
                int(depth_res["max_depth"]),
                float(div_res["H_pair_mean"]),
            ])

    config_tag = f"w{w_new:.4f}_L{l_crit:.4f}_g{gamma_decay:.4f}"
    return config_tag, run, rows

def run_parameter_sweep(max_workers: int = 10) -> None:
    """
    Execute the 27-configuration x 10-run ensemble phase-space sweep in parallel
    across `max_workers` CPU processes, logging steps 21,000..25,000 (stride 40)
    with 500-sample Myrheim-Meyer precision.
    """
    print(f"=== STARTING PARALLEL RRP PHASE-SPACE PARAMETER SWEEP ({max_workers} workers) ===")
    base_out = Path("./rrp_analysis/rrp_sweep_results")
    base_out.mkdir(parents=True, exist_ok=True)
    csv_file = base_out / "rrp_sweep_metrics.csv"

    # Parameter grid (3 x 3 x 3 = 27 configurations)
    w_new_values = [0.1116, 0.1333, 0.1550]
    L_crit_values = [-0.0050, 0.0000, 0.0050]
    gamma_decay_values = [0.8000, 0.9000, 0.9666]

    NUM_RUNS = 10
    MAX_STEPS = 25000
    LOG_START_STEP = 24000
    LOG_INTERVAL = 40
    MM_SAMPLES = 500

    # Build flat list of all 270 trajectory tasks
    tasks = []
    config_idx = 0
    for w_new in w_new_values:
        for l_crit in L_crit_values:
            for gamma_decay in gamma_decay_values:
                config_idx += 1
                for run in range(1, NUM_RUNS + 1):
                    tasks.append((
                        config_idx,
                        w_new,
                        l_crit,
                        gamma_decay,
                        run,
                        MAX_STEPS,
                        LOG_START_STEP,
                        LOG_INTERVAL,
                        MM_SAMPLES,
                    ))

    total_tasks = len(tasks)
    print(f"Queued {total_tasks} trajectories (27 configs x {NUM_RUNS} runs, MM_SAMPLES={MM_SAMPLES})...")

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "w_new", "L_crit", "gamma_decay", "run", "step",
            "num_nodes", "d_est1", "d_est2", "d_est3", "d_est4", "delta_d_hg",
            "mean_delta_n", "max_delta_n", "H_pair"
        ])

        completed = 0
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_run_single_sweep_trajectory, t): t for t in tasks}

            for future in as_completed(futures):
                config_tag, run_id, rows = future.result()
                writer.writerows(rows)
                f.flush()

                completed += 1
                last_row = rows[-1] if rows else None
                if last_row:
                    _, _, _, _, step, n_nodes, d1, d2, d3, d4, d_hg, mean_dn, max_dn, h_pair = last_row
                    d2_s = f"{d2:.3f}" if d2 is not None else "None"
                    d3_s = f"{d3:.3f}" if d3 is not None else "None"
                    d4_s = f"{d4:.3f}" if d4 is not None else "None"
                    hg_s = f"{d_hg:.3f}" if d_hg is not None else "None"
                    print(
                        f"[{completed}/{total_tasks}] {config_tag} (Run {run_id:02d}) | "
                        f"N={n_nodes}, d2={d2_s}, d3={d3_s}, d4={d4_s}, "
                        f"d_HG={hg_s}, <dn>={mean_dn:.1f}, H_pair={h_pair:.4f}"
                    )

    print(f"\nParameter sweep complete! All {total_tasks} trajectories saved to '{csv_file}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relational Reaction Network (RRN) Simulation Engine")
    parser.add_argument(
        "--parameter_sweep",
        action="store_true",
        help="Run the 27-configuration x 10-run ensemble phase-space sweep",
    )
    args = parser.parse_args()

    if args.parameter_sweep:
        run_parameter_sweep(max_workers=6)
    else:
        run_single_simulation()