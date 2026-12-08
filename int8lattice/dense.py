from .accumulators import dot
from .requant import apply
from .saturation import bound
from .tensor import Tensor


def run_dense(plan, source):
    accumulators = (dot(source.values, source.params.zero, channel.values, bias)
                    for channel, bias in zip(plan.channels, plan.bias, strict=True))
    values = [apply(((value, scale),)) + plan.output.zero for value, scale in zip(accumulators, plan.scales, strict=True)]
    codes, saturated = bound(values)
    return Tensor(codes, plan.output), saturated
