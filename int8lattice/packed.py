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


@dataclass(frozen=True)
class ConvPlan:
    spec: object
    input: Quantization
    convolution: Quantization
    output: Quantization
    channels: tuple[WeightChannel, ...]
    bias: tuple[int, ...]
    scales: tuple[Multiplier, ...]
    left: Multiplier = None
    right: Multiplier = None

    @property
    def receptive_field(self):
        return self.spec.receptive_field
