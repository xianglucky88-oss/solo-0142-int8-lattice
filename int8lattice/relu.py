from .requant import apply
from .saturation import bound
from .tensor import Tensor


def run_relu(plan, source):
    values = [apply(((max(0, value - source.params.zero), plan.scale),)) + plan.output.zero for value in source.values]
    codes, saturated = bound(values)
    return Tensor(codes, plan.output), saturated
