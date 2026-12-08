from dataclasses import dataclass
from .arithmetic import QMAX, QMIN
from .feature_params import FeatureQuantization
from .finite import vector
from .qparams import Quantization
from .rounding import divide_nearest
from .saturation import bound


@dataclass(frozen=True)
class Tensor:
    values: tuple[int, ...]
    params: object

    def __post_init__(self):
        if not isinstance(self.params, (Quantization, FeatureQuantization)) or not self.values \
                or any(type(v) is not int or not QMIN <= v <= QMAX for v in self.values):
            raise ValueError('expected nonempty INT8 tensor')
        if isinstance(self.params, FeatureQuantization) and self.params.width != len(self.values):
            raise ValueError('feature quantization width must match tensor width')
        object.__setattr__(self, 'values', tuple(self.values))

    def real(self):
        return self.params.real(self.values) if isinstance(self.params, FeatureQuantization) \
            else tuple((value - self.params.zero) * self.params.scale for value in self.values)


def _quantized_code(value, scale, zero):
    num, den = value.as_integer_ratio()
    scale_num, scale_den = scale.as_integer_ratio()
    return divide_nearest(num * scale_den, den * scale_num) + zero


def quantize(values, params):
    data = vector(values)
    if isinstance(params, FeatureQuantization):
        if params.width != len(data):
            raise ValueError('feature quantization width must match input width')
        unbounded = tuple(_quantized_code(value, scale, zero)
                          for value, scale, zero in zip(data, params.scales, params.zeros, strict=True))
    else:
        scale_num, scale_den = params.scale.as_integer_ratio()
        unbounded = []
        for value in data:
            num, den = value.as_integer_ratio()
            unbounded.append(divide_nearest(num * scale_den, den * scale_num) + params.zero)
    codes, saturated = bound(unbounded)
    return Tensor(codes, params), saturated
