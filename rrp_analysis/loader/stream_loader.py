import os
from loader.snapshot_loader import SnapshotLoader

class SnapshotStream:

    def __init__(self, directory: str):

        self.directory = directory

        self.files = sorted(
            f
            for f in os.listdir(directory)
            if f.endswith(".pkl")
        )

    def __len__(self):

        return len(self.files)

    def stream(self):

        for filename in self.files:

            path = os.path.join(
                self.directory,
                filename
            )

            yield SnapshotLoader.load(path)

    def every(self, n: int):

        for idx, filename in enumerate(self.files):

            if idx % n != 0:
                continue

            path = os.path.join(
                self.directory,
                filename
            )

            yield SnapshotLoader.load(path)