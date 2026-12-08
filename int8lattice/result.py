from dataclasses import dataclass
from .tensor import Tensor


@dataclass(frozen=True)
class Prediction:
    output: Tensor
    trace: object
    saturation: object
