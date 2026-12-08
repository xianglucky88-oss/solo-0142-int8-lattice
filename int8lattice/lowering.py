from .bias import pack_bias
from .node import Add, Dense
from .packed import AddPlan, DensePlan, ReluPlan
from .requant import Multiplier
from .weights import pack_weights


def lower(op, input_params, output, weight_bits=8):
    source = input_params[0]
    multiplier = Multiplier.from_ratio
    if isinstance(op, Dense):
        channels = pack_weights(op.weights, weight_bits)
        bias = tuple(pack_bias(value, source.scale, channel.scale) for value, channel in zip(op.bias, channels, strict=True))
        scales = tuple(multiplier(source.scale * channel.scale / output.scale) for channel in channels)
        return DensePlan(channels, bias, output, scales)
    if isinstance(op, Add):
        return AddPlan(output, multiplier(source.scale / output.scale), multiplier(input_params[1].scale / output.scale))
    return ReluPlan(output, multiplier(source.scale / output.scale))
