from dataclasses import dataclass, field
from types import MappingProxyType
from .feature_params import from_feature_ranges
from .feature_ranges import FeatureExtrema
from .qparams import from_range
from .ranges import Extrema
from .reference import reference_trace


@dataclass(frozen=True)
class Calibration:
    graph: object
    samples: int
    ranges: object
    quantization: object
    feature_nodes: object = frozenset()
    feature_ranges: object = field(default_factory=lambda: MappingProxyType({}))


def calibrate(graph, samples, *, feature_nodes=()):
    requested = frozenset(feature_nodes)
    unknown = requested - ({'input', *(name for name, _ in graph.nodes)})
    if unknown:
        raise ValueError(f'feature quantization targets unknown nodes: {sorted(unknown)}')
    extrema = Extrema()
    feature_extrema = FeatureExtrema()
    count = 0
    for sample in samples:
        trace = reference_trace(graph, sample)
        extrema.observe(trace)
        feature_extrema.observe({name: trace[name] for name in requested})
        count += 1
    if not count:
        raise ValueError('calibration set is empty')
    feature_bounds = {name: tuple(bounds) for name, bounds in feature_extrema.bounds.items()}
    params = {name: from_range(*limits) for name, limits in extrema.bounds.items()}
    for name, bounds in feature_bounds.items():
        params[name] = from_feature_ranges(bounds)
    return Calibration(graph, count, MappingProxyType(extrema.bounds), MappingProxyType(params),
                       frozenset(requested), MappingProxyType(feature_bounds))
