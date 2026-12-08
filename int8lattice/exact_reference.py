"""Independent infinite-precision reference for int32-only deployment.

The device lane in :mod:`int8lattice.device` is deliberately constrained to
32-bit words.  This module is the *independent* auditor: it performs the same
quantized Dense computation with unbounded Python integers and explicit
fixed-point arithmetic, so a bug in the device word handling cannot hide
behind a shared accumulator implementation.

Two reference levels are offered:

* :func:`reference_dense` evaluates a packed
  :class:`~int8lattice.packed.DensePlan` against stored INT8 codes with
  infinite-precision integers.  This is the reference the deployed lanes must
  match exactly, including the biased dot product, the re-quantisation code
  and the saturation count.
* :func:`fractional_reference_dense` starts from the original floating-point
  weights/bias and rational scales (``Fraction``), quantising them inside the
  reference.  It documents the "infinite precision dot product at the original
  output boundary" behaviour and confirms the packed integer plan already
  captures every cancellation term.

The module also owns the permutation/batch invariance helpers required by the
deployment contract: reordering input dimensions together with the weight
columns, or changing sample order/batching, must not change per-channel
results.
"""

from fractions import Fraction

from .arithmetic import QMAX, QMIN
from .requant import apply as host_requant
from .rounding import round_real


def reference_dense(dense_plan, activation):
    """Infinite-precision reference for a packed Dense kernel.

    Returns a dict with the per-channel exact biased dot products, the
    re-quantised output codes and the total saturation count.  All arithmetic
    is unbounded; no device word is constructed here.
    """
    zero = activation.params.zero
    stored = activation.values
    dots, codes, saturated = [], [], 0
    for channel, bias, multiplier in zip(dense_plan.channels, dense_plan.bias,
                                         dense_plan.scales, strict=True):
        if len(channel.values) != len(stored):
            raise ValueError('activation width does not match the weight channel')
        exact = bias + sum((x - zero) * w
                           for x, w in zip(stored, channel.values, strict=True))
        dots.append(exact)
        # The host requant path is integer-exact but unbounded.
        code = host_requant(((exact, multiplier),)) + dense_plan.output.zero
        clamped = min(QMAX, max(QMIN, code))
        saturated += clamped != code
        codes.append(clamped)
    return {
        'dots': tuple(dots),
        'codes': tuple(codes),
        'saturation_count': saturated,
    }


def fractional_reference_dense(weights, bias, input_values, input_scale,
                               weight_scales, weight_bits, output_scale,
                               output_zero):
    """Rational (infinite precision) reference built from the real quantities.

    Each weight channel is symmetrically quantised to its declared width and
    the bias is packed at ``input_scale * weight_scale`` exactly as the
    compiler does, but every intermediate value is a :class:`Fraction`.  The
    final rounding/saturation mirrors the integer output boundary.
    """
    rows = []
    for row, scale, bits in zip(weights, weight_scales, weight_bits, strict=True):
        limit = (1 << (bits - 1)) - 1
        rows.append(tuple(max(-limit, min(limit, round_real(Fraction(v) / Fraction(scale))))
                          for v in row))
    outputs = []
    for row, b_value, w_scale, bits in zip(rows, bias, weight_scales, weight_bits, strict=True):
        limit = (1 << (bits - 1)) - 1
        bn = Fraction(b_value) / (Fraction(input_scale) * Fraction(w_scale))
        bias_code = round_real(bn)
        dot = bias_code + sum(Fraction(x) * Fraction(w)
                              for x, w in zip(input_values, row, strict=True))
        scaled = dot * Fraction(input_scale) * Fraction(w_scale) / Fraction(output_scale)
        code = round_real(scaled) + output_zero
        outputs.append(min(QMAX, max(QMIN, code)))
    return tuple(outputs)


def permute_dimensions(dense_plan, activation, order):
    """Apply the same dimension permutation to activations and weight columns.

    Returns a ``(plan, activation)`` pair with identical per-channel math.
    *order* is a permutation of the input dimension indices.
    """
    width = len(activation.values)
    if sorted(order) != list(range(width)):
        raise ValueError('dimension order must be a permutation of the input width')
    permuted_values = tuple(activation.values[i] for i in order)
    permuted_activation = type(activation)(permuted_values, activation.params)
    from .weights import WeightChannel
    permuted_channels = tuple(
        WeightChannel(tuple(channel.values[i] for i in order), channel.scale, channel.bits)
        for channel in dense_plan.channels
    )
    from .packed import DensePlan
    permuted_plan = DensePlan(permuted_channels, dense_plan.bias, dense_plan.output,
                              dense_plan.scales)
    return permuted_plan, permuted_activation


def deploy_batch(dense_plan, activations):
    """Deploy every activation independently, preserving sample identity.

    Batching never reuses accumulators across samples, so splitting, merging
    or reordering the batch leaves each sample's per-channel result untouched.
    """
    from .device import deploy_dense
    return tuple(deploy_dense(dense_plan, activation) for activation in activations)
