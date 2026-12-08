from .feature_packed import FeatureAddPlan, FeatureDensePlan, FeatureReluPlan
from .requant import apply
from .saturation import bound
from .tensor import Tensor


from .feature_packed import FeatureAddPlan, FeatureDensePlan, FeatureReluPlan
from .requant import apply
from .rounding import divide_nearest
from .saturation import bound
from .tensor import Tensor


def run_feature_dense(plan, source):
    """Single-rounding per-feature Dense.

    All integer terms (anchor-domain bias, the anchor input, and every rescaled input) are
    normalized onto one common fixed-point scale and summed exactly; the single nearest
    (ties away from zero) division produces the output feature code.
    """
    width = plan.input.width
    inputs = [value - zero for value, zero in zip(source.values, plan.input.zeros, strict=True)]
    values = []
    for c, channel in enumerate(plan.channels):
        offset = c * width
        anchor = channel.anchor_index
        output_shift = channel.output_multiplier.shift
        input_shifts = [plan.input_multipliers[offset + j].shift
                        for j in range(width) if j != anchor and channel.weights[j] != 0]
        common = max(0, output_shift, *input_shifts)
        numerator = (channel.bias * channel.output_multiplier.mantissa) << (common - output_shift)
        numerator += (inputs[anchor] * channel.weights[anchor]
                      * channel.output_multiplier.mantissa) << (common - output_shift)
        for j in range(width):
            weight = channel.weights[j]
            if j == anchor or weight == 0:
                continue
            multiplier = plan.input_multipliers[offset + j]
            scale = common - multiplier.shift - output_shift
            term = weight * inputs[j] * multiplier.mantissa * channel.output_multiplier.mantissa
            numerator += term << scale if scale >= 0 else term >> (-scale)
        values.append(divide_nearest(numerator, 1 << common) + plan.output.zeros[c])
    codes, saturated = bound(values)
    return Tensor(codes, plan.output), saturated


def run_feature_add(plan, left, right):
    left_inputs = [value - zero for value, zero in zip(left.values, plan.left.zeros, strict=True)]
    right_inputs = [value - zero for value, zero in zip(right.values, plan.right.zeros, strict=True)]
    values = [
        apply(((left_inputs[j], plan.left_multipliers[j]),
               (right_inputs[j], plan.right_multipliers[j]))) + plan.output.zeros[j]
        for j in range(plan.output.width)
    ]
    codes, saturated = bound(values)
    return Tensor(codes, plan.output), saturated


def run_feature_relu(plan, source):
    inputs = [max(0, value - zero) for value, zero in zip(source.values, plan.source.zeros, strict=True)]
    values = [
        apply(((inputs[j], plan.multipliers[j]),)) + plan.output.zeros[j]
        for j in range(plan.output.width)
    ]
    codes, saturated = bound(values)
    return Tensor(codes, plan.output), saturated


def dispatch_feature(plan, arguments):
    if isinstance(plan, FeatureDensePlan):
        return run_feature_dense(plan, *arguments)
    if isinstance(plan, FeatureAddPlan):
        return run_feature_add(plan, *arguments)
    if isinstance(plan, FeatureReluPlan):
        return run_feature_relu(plan, *arguments)
    raise ValueError('unsupported feature kernel')
