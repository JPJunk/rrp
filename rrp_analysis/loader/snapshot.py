from dataclasses import dataclass
from typing import Dict
from typing import Optional
from typing import Set
from typing import Tuple

Event = Tuple[int, int]

@dataclass(slots=True)
class Snapshot:
    """
    Immutable view of one saved RRP timestep.
    """

    step: int

    nodes: list[int]

    weights: Dict[int, Dict[int, float]]

    states: Dict[int, Dict[int, float]]

    event_set: Set[Event]

    causal_past: Dict[Event, Dict[Event, float]]

    metadata: Optional[dict] = None

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def event_count(self) -> int:
        return len(self.event_set)