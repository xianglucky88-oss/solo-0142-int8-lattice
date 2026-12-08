from .bias import pack_bias
from .feature_packed import FeatureAddPlan, FeatureDenseChannel, FeatureDensePlan, FeatureReluPlan
from .feature_params import scales_of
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


def lower_feature(op, input_params, output, weight_bits=8):
    multiplier = Multiplier.from_ratio
    source = input_params[0]
    input_scales = scales_of(source)
    output_scales = scales_of(output)
    if isinstance(op, Dense):
        packed = pack_weights(op.weights, weight_bits)
        width = len(input_scales)
        channels = []
        anchor_indices = []
        for c, channel in enumerate(packed):
            active = tuple(j for j in range(width) if channel.values[j] != 0)
            anchor_index = max(active, key=lambda j: input_scales[j], default=0)
            anchor_scale = input_scales[anchor_index]
            bias = pack_bias(op.bias[c], anchor_scale, channel.scale)
            output_multiplier = multiplier(anchor_scale * channel.scale / output_scales[c])
            channels.append(FeatureDenseChannel(channel.values, channel.bits, anchor_index,
                                                bias, output_multiplier))
            anchor_indices.append(anchor_index)
        # Input j -> channel anchor a uses s_j / s_a (<= 1); the anchor's own entry is identity.
        input_multipliers = tuple(
            multiplier(input_scales[j] / input_scales[anchor_indices[c]])
            for c in range(len(packed)) for j in range(width)
        )
        return FeatureDensePlan(tuple(channels), source, output, input_multipliers)
    if isinstance(op, Add):
        right = input_params[1]
        left_multipliers = tuple(multiplier(scale / output_scales[j])
                                 for j, scale in enumerate(scales_of(source)))
        right_multipliers = tuple(multiplier(scale / output_scales[j])
                                  for j, scale in enumerate(scales_of(right)))
        return FeatureAddPlan(output, source, right, left_multipliers, right_multipliers)
    multipliers = tuple(multiplier(scale / output_scales[j])
                        for j, scale in enumerate(input_scales))
    return FeatureReluPlan(output, source, multipliers)
