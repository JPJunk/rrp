from __future__ import annotations

import numpy as np

import config as cfg
from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult

DEFAULT_MODES = list(range(2, 26))


def _extract_latest_phases(snapshot: Snapshot, nodes: list[int]) -> np.ndarray:
    """Extract the most recent internal phase x_i for each node in `nodes`."""
    phases: list[float] = []
    for node in nodes:
        state_history = snapshot.states.get(node)
        if not state_history:
            continue
        latest_step = max(state_history.keys())
        phases.append(state_history[latest_step])
    return np.array(phases, dtype=np.float64)

def _compute_multipoles(
    phases: np.ndarray,
    modes: list[int],
    prefix: str = "Q",
) -> dict[str, float]:
    """
    Evaluate circular harmonic order parameters Q_k = |(1/|S|) sum_{j in S} exp(i * k * x_j)|
    across all integer modes k in `modes`.
    """
    if phases.size == 0:
        return {f"{prefix}{k}": 0.0 for k in modes}

    modes_arr = np.array(modes, dtype=np.float64)
    # Shape: (num_modes, num_nodes)
    exponentials = np.exp(1j * np.outer(modes_arr, phases))
    q_values = np.abs(np.mean(exponentials, axis=1))

    return {f"{prefix}{k}": float(q_val) for k, q_val in zip(modes, q_values)}

class HarmonicSpectrum(BaseObservable):
    """Global circular harmonic multipole spectrum Q_k^global across all active units."""

    name = "harmonic_spectrum"
    csv_filename = "harmonic_spectrum.csv"

    def __init__(self, modes: list[int] | None = None) -> None:
        self.modes = modes if modes is not None else list(DEFAULT_MODES)

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        phases = _extract_latest_phases(snapshot, snapshot.nodes)
        values = _compute_multipoles(phases, self.modes, prefix="Q")

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values=values,
        )

class HubHarmonicSpectrum(BaseObservable):
    """Circular harmonic multipole spectrum Q_k^hub evaluated over the top-N highest-degree hubs."""

    name = "hub_harmonic_spectrum"
    csv_filename = "hub_harmonic_spectrum.csv"

    def __init__(
        self,
        top_n: int = 50,
        modes: list[int] | None = None,
        w_min: float = cfg.MIN_WEIGHT,
    ) -> None:
        self.top_n = top_n
        self.modes = modes if modes is not None else list(DEFAULT_MODES)
        self.w_min = w_min

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        degrees = {
            node: sum(
                1 for w in snapshot.weights.get(node, {}).values() if w > self.w_min
            )
            for node in snapshot.nodes
        }

        hubs = sorted(degrees, key=degrees.get, reverse=True)[: self.top_n]
        phases = _extract_latest_phases(snapshot, hubs)
        if phases.size == 0:
            phases = np.array([0.0], dtype=np.float64)

        values = _compute_multipoles(phases, self.modes, prefix="Q")

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values=values,
        )

class PrimeSpectrum(BaseObservable):
    """Global circular harmonic order parameters evaluated specifically at prime modes."""

    name = "prime_spectrum"
    csv_filename = "prime_spectrum.csv"

    PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        phases = _extract_latest_phases(snapshot, snapshot.nodes)
        values = _compute_multipoles(phases, self.PRIMES, prefix="P")

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values=values,
        )

