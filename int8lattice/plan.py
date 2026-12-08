from dataclasses import dataclass
from .qparams import Quantization


@dataclass(frozen=True)
class Instruction:
    name: str
    sources: tuple[str, ...]
    kernel: object


@dataclass(frozen=True)
class Plan:
    graph: object
    input_params: Quantization
    instructions: tuple[Instruction, ...]
