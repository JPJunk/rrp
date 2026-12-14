from abc import ABC, abstractmethod
from loader.snapshot import Snapshot
from storage.schema import ObservableResult


class BaseObservable(ABC):
    """Abstract base class for all RRP network and causal observables."""

    name: str = "base"
    csv_filename: str = ""
    interval: str = "fast"  # "fast" or "full"

    @abstractmethod
    def measure(self, snapshot: Snapshot) -> ObservableResult:
        """Compute observable values from a single immutable Snapshot."""
        raise NotImplementedError

