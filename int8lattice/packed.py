from dataclasses import dataclass
from .qparams import Quantization
from .requant import Multiplier
from .weights import WeightChannel


@dataclass(frozen=True)
class DensePlan:
    channels: tuple[WeightChannel, ...]
    bias: tuple[int, ...]
    output: Quantization
    scales: tuple[Multiplier, ...]


@dataclass(frozen=True)
class AddPlan:
    output: Quantization
    left: Multiplier
    right: Multiplier


@dataclass(frozen=True)
class ReluPlan:
    output: Quantization
    scale: Multiplier
