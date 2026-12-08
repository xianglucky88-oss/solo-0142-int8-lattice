"""Independent exact integer reference.

This interpreter re-derives every output code from the published integer payloads without
calling the runtime kernels, so matching results prove both implementations follow the same
half-tie-away-from-zero, INT8 saturation and single-rounding-per-operator rules.
"""
from .arithmetic import clamp
from .feature_packed import FeatureAddPlan, FeatureDensePlan, FeatureReluPlan
from .packed import AddPlan, DensePlan, ReluPlan
from .rounding import divide_nearest
from .tensor import quantize


def _fused(terms, shift, bias=0):
    numerator = bias << shift
    for value, multiplier in terms:
        scaled = value * multiplier.mantissa
        numerator += scaled << (shift - multiplier.shift)
    return divide_nearest(numerator, 1 << shift)


def _saturate(codes):
    return tuple(clamp(code) for code in codes)


def _reference_dense(plan, source):
    if isinstance(plan, FeatureDensePlan):
        width = plan.input.width
        inputs = [code - zero for code, zero in zip(source.values, plan.input.zeros, strict=True)]
        result = []
        for c, channel in enumerate(plan.channels):
            anchor = channel.anchor_index
            output_shift = channel.output_multiplier.shift
            output_mantissa = channel.output_multiplier.mantissa
            input_shifts = [plan.input_multipliers[c * width + j].shift
                            for j in range(width) if j != anchor and channel.weights[j] != 0]
            common = max(0, output_shift, *input_shifts)
            total = (channel.bias * output_mantissa) << (common - output_shift)
            total += (inputs[anchor] * channel.weights[anchor]
                      * output_mantissa) << (common - output_shift)
            for j in range(width):
                weight = channel.weights[j]
                if j == anchor or weight == 0:
                    continue
                multiplier = plan.input_multipliers[c * width + j]
                scale = common - multiplier.shift - output_shift
                piece = weight * inputs[j] * multiplier.mantissa * output_mantissa
                total += piece << scale if scale >= 0 else piece >> (-scale)
            result.append(divide_nearest(total, 1 << common) + plan.output.zeros[c])
        return _saturate(tuple(result))
    centered = [code - source.params.zero for code in source.values]
    shift = max(0, *(multiplier.shift for multiplier in plan.scales))
    result = []
    for channel, bias, multiplier in zip(plan.channels, plan.bias, plan.scales, strict=True):
        accumulated = bias + sum(value * weight for value, weight in zip(centered, channel.values, strict=True))
        result.append(_fused(((accumulated, multiplier),), shift) + plan.output.zero)
    return _saturate(tuple(result))


def _reference_add(plan, left, right):
    if isinstance(plan, FeatureAddPlan):
        left_inputs = [code - zero for code, zero in zip(left.values, plan.left.zeros, strict=True)]
        right_inputs = [code - zero for code, zero in zip(right.values, plan.right.zeros, strict=True)]
        shift = max(0, *(m.shift for pair in (plan.left_multipliers, plan.right_multipliers) for m in pair))
        result = [
            _fused(((left_inputs[j], plan.left_multipliers[j]),
                    (right_inputs[j], plan.right_multipliers[j])), shift) + plan.output.zeros[j]
            for j in range(plan.output.width)
        ]
        return _saturate(tuple(result))
    a = [code - left.params.zero for code in left.values]
    b = [code - right.params.zero for code in right.values]
    shift = max(0, plan.left.shift, plan.right.shift)
    result = [_fused(((a[j], plan.left), (b[j], plan.right)), shift) + plan.output.zero
              for j in range(len(a))]
    return _saturate(tuple(result))


def _reference_relu(plan, source):
    if isinstance(plan, FeatureReluPlan):
        inputs = [max(0, code - zero) for code, zero in zip(source.values, plan.source.zeros, strict=True)]
        shift = max(0, *(multiplier.shift for multiplier in plan.multipliers))
        result = [_fused(((inputs[j], plan.multipliers[j]),), shift) + plan.output.zeros[j]
                  for j in range(plan.output.width)]
        return _saturate(tuple(result))
    inputs = [max(0, code - source.params.zero) for code in source.values]
    shift = max(0, plan.scale.shift)
    result = [_fused(((value, plan.scale),), shift) + plan.output.zero for value in inputs]
    return _saturate(tuple(result))


def reference_predict(plan, sample):
    """Exact integer trace: node name -> integer code tuple, derived independently of kernels."""
    source, _ = quantize(sample, plan.input_params)
    values = {'input': source}
    for instruction in plan.instructions:
        kernel = instruction.kernel
        arguments = tuple(values[name] for name in instruction.sources)
        if isinstance(kernel, (DensePlan, FeatureDensePlan)):
            codes = _reference_dense(kernel, *arguments)
        elif isinstance(kernel, (AddPlan, FeatureAddPlan)):
            codes = _reference_add(kernel, *arguments)
        elif isinstance(kernel, (ReluPlan, FeatureReluPlan)):
            codes = _reference_relu(kernel, *arguments)
        else:
            raise ValueError('unknown integer kernel in plan')
        values[instruction.name] = type(source)(codes, kernel.output)
    return values
