from math import fsum
from .finite import vector
from .node import Add, Dense


def apply_float(op, values):
    if isinstance(op, Dense):
        source = values[op.source]
        return vector(fsum(x * w for x, w in zip(source, row, strict=True)) + b for row, b in zip(op.weights, op.bias, strict=True))
    if isinstance(op, Add):
        return vector(a + b for a, b in zip(values[op.left], values[op.right], strict=True))
    return tuple(max(0.0, value) for value in values[op.source])
