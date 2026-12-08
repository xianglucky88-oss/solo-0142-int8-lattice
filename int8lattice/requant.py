from dataclasses import dataclass
from math import frexp, isfinite, ldexp
from .rounding import divide_nearest, round_real


@dataclass(frozen=True)
class Multiplier:
    mantissa: int
    shift: int

    @classmethod
    def from_ratio(cls, factor):
        if not isfinite(factor) or factor <= 0:
            raise ValueError('requantization ratio is outside the supported range')
        fraction, exponent = frexp(factor)
        return cls(round_real(ldexp(fraction, 31)), 31 - exponent)


def apply(terms):
    shift = max(0, *(multiplier.shift for _, multiplier in terms))
    numerator = sum((value * multiplier.mantissa) << (shift - multiplier.shift) for value, multiplier in terms)
    return divide_nearest(numerator, 1 << shift)
