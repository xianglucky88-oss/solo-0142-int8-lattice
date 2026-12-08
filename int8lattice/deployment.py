"""Deployable integer payloads: every published field is an integer or integer-derived metadata."""
from .feature_packed import FeatureAddPlan, FeatureDensePlan, FeatureReluPlan
from .feature_params import FeatureQuantization
from .packed import AddPlan, DensePlan, ReluPlan
from .precision_layout import encode_weights


def _activation_params(params):
    if isinstance(params, FeatureQuantization):
        return {
            'mode': 'per_feature',
            'width': params.width,
            'scales': list(params.scales),
            'zeros': list(params.zeros),
        }
    return {'mode': 'per_tensor', 'scale': params.scale, 'zero': params.zero}


def _kernel_payload(kernel):
    if isinstance(kernel, (DensePlan, FeatureDensePlan)):
        if isinstance(kernel, FeatureDensePlan):
            return {
                'op': 'dense',
                'mode': 'per_feature',
                'weight_codes': [list(channel.weights) for channel in kernel.channels],
                'weight_bits': [channel.weight_bits for channel in kernel.channels],
                'anchor_index': [channel.anchor_index for channel in kernel.channels],
                'bias_codes': [channel.bias for channel in kernel.channels],
                'input_multipliers': [{'mantissa': m.mantissa, 'shift': m.shift}
                                      for m in kernel.input_multipliers],
                'output_multipliers': [{'mantissa': channel.output_multiplier.mantissa,
                                        'shift': channel.output_multiplier.shift}
                                       for channel in kernel.channels],
                'output': _activation_params(kernel.output),
            }
        return {
            'op': 'dense',
            'mode': 'per_tensor',
            'weight_codes': [list(channel.values) for channel in kernel.channels],
            'weight_bits': [channel.bits for channel in kernel.channels],
            'bias_codes': list(kernel.bias),
            'multipliers': [{'mantissa': m.mantissa, 'shift': m.shift} for m in kernel.scales],
            'output': _activation_params(kernel.output),
        }
    if isinstance(kernel, (AddPlan, FeatureAddPlan)):
        if isinstance(kernel, FeatureAddPlan):
            return {
                'op': 'add',
                'left': [{'mantissa': m.mantissa, 'shift': m.shift} for m in kernel.left_multipliers],
                'right': [{'mantissa': m.mantissa, 'shift': m.shift} for m in kernel.right_multipliers],
                'output': _activation_params(kernel.output),
            }
        return {
            'op': 'add',
            'left': {'mantissa': kernel.left.mantissa, 'shift': kernel.left.shift},
            'right': {'mantissa': kernel.right.mantissa, 'shift': kernel.right.shift},
            'output': _activation_params(kernel.output),
        }
    if isinstance(kernel, (ReluPlan, FeatureReluPlan)):
        multipliers = kernel.multipliers if isinstance(kernel, FeatureReluPlan) else (kernel.scale,)
        return {
            'op': 'relu',
            'multipliers': [{'mantissa': m.mantissa, 'shift': m.shift} for m in multipliers],
            'output': _activation_params(kernel.output),
        }
    raise ValueError('unknown kernel in plan')


def integer_manifest(plan):
    """Structured per-node integer codes and fixed-point multipliers for integer-only devices."""
    return {
        'input': _activation_params(plan.input_params),
        'nodes': [
            {'name': instruction.name, 'sources': list(instruction.sources),
             'kernel': _kernel_payload(instruction.kernel)}
            for instruction in plan.instructions
        ],
        'weight_payload_bytes': len(encode_weights(plan)),
    }


def integer_codes(prediction):
    """Per-node INT8 code tuples actually produced during a prediction."""
    return {name: list(tensor.values) for name, tensor in prediction.trace.items()}


def saturation_counts(prediction):
    return dict(prediction.saturation)
