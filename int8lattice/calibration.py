from dataclasses import dataclass
from types import MappingProxyType
from .qparams import from_range
from .ranges import Extrema
from .reference import reference_trace


@dataclass(frozen=True)
class Calibration:
    graph: object
    samples: int
    ranges: object
    quantization: object


def calibrate(graph, samples):
    extrema = Extrema()
    count = 0
    for sample in samples:
        extrema.observe(reference_trace(graph, sample))
        count += 1
    if not count:
        raise ValueError('calibration set is empty')
    params = {name: from_range(*limits) for name, limits in extrema.bounds.items()}
    return Calibration(graph, count, MappingProxyType(extrema.bounds), MappingProxyType(params))
