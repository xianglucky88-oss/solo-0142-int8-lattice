from dataclasses import dataclass
from .arithmetic import QMAX, QMIN
from .finite import vector
from .qparams import Quantization
from .rounding import divide_nearest
from .saturation import bound


@dataclass(frozen=True)
class Tensor:
    values: tuple[int, ...]
    params: Quantization

    def __post_init__(self):
        if not isinstance(self.params, Quantization) or not self.values or any(type(v) is not int or not QMIN <= v <= QMAX for v in self.values):
            raise ValueError('expected nonempty INT8 tensor')
        object.__setattr__(self, 'values', tuple(self.values))

    def real(self):
        return tuple((value - self.params.zero) * self.params.scale for value in self.values)


def quantize(values, params):
    data = vector(values)
    scale_num, scale_den = params.scale.as_integer_ratio()
    unbounded = []
    for value in data:
        num, den = value.as_integer_ratio()
        unbounded.append(divide_nearest(num * scale_den, den * scale_num) + params.zero)
    codes, saturated = bound(unbounded)
    return Tensor(codes, params), saturated
