from dataclasses import dataclass

@dataclass(slots=True)
class ObservableResult:

    step: int

    observable: str

    values: dict