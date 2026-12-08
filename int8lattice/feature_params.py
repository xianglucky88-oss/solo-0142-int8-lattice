from dataclasses import dataclass
from math import isfinite
from .arithmetic import QMAX, QMIN
from .qparams import from_range


@dataclass(frozen=True)
class FeatureQuantization:
    """Per-feature signed asymmetric INT8 parameters, each range containing zero."""

    scales: tuple[float, ...]
    zeros: tuple[int, ...]

    def __post_init__(self):
        if not self.scales or len(self.scales) != len(self.zeros):
            raise ValueError('feature quantization needs one scale and zero per feature')
        if any(not isfinite(scale) or scale <= 0 for scale in self.scales):
            raise ValueError('feature scales must be finite and positive')
        if any(type(zero) is not int or not QMIN <= zero <= QMAX for zero in self.zeros):
            raise ValueError('feature zeros must be signed INT8 codes')
        object.__setattr__(self, 'scales', tuple(self.scales))
        object.__setattr__(self, 'zeros', tuple(self.zeros))

    @property
    def width(self):
        return len(self.scales)

    def real(self, values):
        return tuple((value - zero) * scale for value, scale, zero in zip(values, self.scales, self.zeros, strict=True))


def from_feature_ranges(bounds):
    """Each (low, high) is widened to contain zero; an always-zero feature stays exact."""
    params = tuple(from_range(low, high) for low, high in bounds)
    return FeatureQuantization(tuple(item.scale for item in params), tuple(item.zero for item in params))


def scales_of(params):
    return params.scales if isinstance(params, FeatureQuantization) else (params.scale,)
