from dataclasses import dataclass
from math import isfinite
from .arithmetic import MIN_SCALE, QMAX, QMIN, clamp
from .rounding import round_real


@dataclass(frozen=True)
class Quantization:
    scale: float
    zero: int

    def __post_init__(self):
        if not isfinite(self.scale) or self.scale <= 0 or type(self.zero) is not int or not QMIN <= self.zero <= QMAX:
            raise ValueError('invalid INT8 quantization parameters')


def from_range(low, high):
    low, high = min(low, 0.0), max(high, 0.0)
    if low == high:
        return Quantization(1.0, 0)
    scale = max(high / 255 - low / 255, MIN_SCALE)
    return Quantization(scale, clamp(QMIN - round_real(low / scale)))
