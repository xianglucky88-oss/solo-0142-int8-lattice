from dataclasses import dataclass
from .arithmetic import MIN_SCALE
from .rounding import round_real


@dataclass(frozen=True)
class WeightChannel:
    values: tuple[int, ...]
    scale: float
    bits: int = 8


def pack_weights(rows, bits=8):
    widths = (bits,) * len(rows) if type(bits) is int else bits
    if not isinstance(widths, tuple) or len(widths) != len(rows) or any(type(width) is not int or width not in (8, 16) for width in widths):
        raise ValueError('weight precision must specify 8 or 16 bits per output channel')
    packed = []
    for row, width in zip(rows, widths, strict=True):
        limit = (1 << (width - 1)) - 1
        radius = max(map(abs, row))
        scale = max(radius / limit, MIN_SCALE) if radius else 1.0
        codes = tuple(max(-limit, min(limit, round_real(value / scale))) for value in row)
        packed.append(WeightChannel(codes, scale, width))
    return tuple(packed)
