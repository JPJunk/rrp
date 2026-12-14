import pickle
from loader.snapshot import Snapshot

class SnapshotLoader:

    @staticmethod
    def load(path: str) -> Snapshot:

        with open(path, "rb") as f:
            data = pickle.load(f)

        return Snapshot(
            step=data["step"],
            nodes=data["nodes_list"],
            weights=data["weights_matrix"],
            states=data["node_states"],
            event_set=data["event_set"],
            causal_past=data["causal_past"],
            metadata={}
        )