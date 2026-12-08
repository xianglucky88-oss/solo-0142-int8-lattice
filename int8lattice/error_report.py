from dataclasses import dataclass
from math import fsum


@dataclass(frozen=True)
class Error:
    values: int
    max_absolute: float
    mean_absolute: float
    saturation: int


def summarize(errors, saturation):
    return Error(len(errors), max(errors), fsum(value / len(errors) for value in errors), saturation)
