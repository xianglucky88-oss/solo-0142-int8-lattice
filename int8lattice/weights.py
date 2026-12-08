from dataclasses import dataclass
from .arithmetic import MIN_SCALE
from .rounding import round_real


@dataclass(frozen=True)
class WeightChannel:
    values: tuple[int, ...]
    scale: float


def pack_weights(rows):
    packed = []
    for row in rows:
        radius = max(map(abs, row))
        scale = max(radius / 127, MIN_SCALE) if radius else 1.0
        packed.append(WeightChannel(tuple(max(-127, min(127, round_real(value / scale))) for value in row), scale))
    return tuple(packed)
