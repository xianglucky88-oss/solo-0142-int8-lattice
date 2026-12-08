from dataclasses import dataclass
from .finite import vector


@dataclass(frozen=True)
class Dense:
    source: str
    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, 'weights', tuple(vector(row) for row in self.weights))
        object.__setattr__(self, 'bias', vector(self.bias, len(self.weights)))


@dataclass(frozen=True)
class Add:
    left: str
    right: str


@dataclass(frozen=True)
class ReLU:
    source: str
