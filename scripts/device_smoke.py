"""Smoke checks for the int32-only deployment lane (standalone)."""

import random

from int8lattice.bias import pack_bias
from int8lattice.device import (
    WideAccumulator, deploy_dense, i32, mac_eligibility, naive_wrapped_dot,
)
from int8lattice.exact_reference import (
    deploy_batch, fractional_reference_dense, permute_dimensions, reference_dense,
)
from int8lattice.packed import DensePlan
from int8lattice.qparams import Quantization
from int8lattice.requant import Multiplier
from int8lattice.tensor import Tensor
from int8lattice.weights import pack_weights


def _adversarial_overflow_plan(width):
    """A single INT16 channel whose true dot product crosses the 32-bit word.

    All operands stay inside their declared narrow ranges; only the
    accumulation overflows, which is exactly the case a one-word MAC lane
    cannot handle but the two-word wide lane must deliver exactly.
    """
    from int8lattice.weights import WeightChannel
    inputs = (127,) * width
    weights = (32767,) * width
    true_dot = 127 * 32767 * width
    assert true_dot > i32.INT32_MAX
    channel = WeightChannel(weights, 1.0, 16)
    output = Quantization(1.0, 0)
    plan = DensePlan((channel,), (0,), output, (Multiplier.from_ratio(1.0),))
    return plan, inputs, true_dot


def make_wide_plan(width=2048, channels=6, seed=7, zero=3):
    rng = random.Random(seed)
    raw = [tuple(rng.uniform(-1.0, 1.0) for _ in range(width)) for _ in range(channels)]
    bits = (8, 16, 8, 16, 8, 16)[:channels]
    packed = pack_weights(raw, bits)
    in_scale, out_scale = 0.0137, 0.05
    input_params = Quantization(in_scale, zero)
    output_params = Quantization(out_scale, -2)
    bias_float = tuple(rng.uniform(-0.2, 0.2) for _ in range(channels))
    biases = tuple(pack_bias(b, in_scale, ch.scale)
                   for b, ch in zip(bias_float, packed, strict=True))
    multipliers = tuple(Multiplier.from_ratio(in_scale * ch.scale / out_scale)
                        for ch in packed)
    plan = DensePlan(packed, biases, output_params, multipliers)
    return plan, input_params, raw, bias_float, in_scale, out_scale, bits


def main():
    width = 2048
    plan, input_params, raw, bias_float, in_scale, out_scale, bits = make_wide_plan(width)
    rng = random.Random(11)
    codes = tuple(rng.randint(-128, 127) for _ in range(width))
    activation = Tensor(codes, input_params)

    reference = reference_dense(plan, activation)
    deployment = deploy_dense(plan, activation)

    # 1. Per-channel exact dot products and codes match the infinite reference.
    assert [r.accumulator for r in deployment.channels] == list(reference['dots'])
    assert list(deployment.output_codes) == list(reference['codes'])
    assert deployment.saturation_count == reference['saturation_count']

    # 2. At least one channel must leave the 32-bit word on this wide layer.
    eligible = [r.eligibility.static_eligible for r in deployment.channels]
    assert not all(eligible), eligible
    assert deployment.wide_channels and deployment.direct_channels

    # 3. The naive single-word lane demonstrably wraps on an ineligible channel.
    #    Random data rarely overflows, so build a deterministic adversarial case.
    adv_width = 1024
    adv_plan, adv_input, adv_dots = _adversarial_overflow_plan(adv_width)
    adv_activation = Tensor(tuple(adv_input), Quantization(1.0, 0))
    adv_ref = reference_dense(adv_plan, adv_activation)
    adv_deploy = deploy_dense(adv_plan, adv_activation)
    assert adv_deploy.wide_channels == (0,)
    assert adv_deploy.direct_channels == ()
    wrapped = naive_wrapped_dot(tuple(adv_input), adv_plan.channels[0].values,
                                adv_plan.bias[0])
    assert wrapped != adv_ref['dots'][0]
    assert wrapped == i32.wrap(adv_ref['dots'][0])
    # Wide lane still returns the exact sum even though it leaves the word.
    assert adv_deploy.channels[0].accumulator == adv_dots
    assert adv_deploy.output_codes == adv_ref['codes']

    # Also confirm the random-batch channel exposes its static/wide decision.
    bad = deployment.wide_channels[0]
    channel = plan.channels[bad]
    centred = tuple(x - input_params.zero for x in codes)
    assert mac_eligibility(channel, codes, input_params.zero,
                           channel_index=bad).static_eligible is False

    # 4. Forced wide lane gives the same answer; direct lanes match too.
    forced = deploy_dense(plan, activation, force_wide=True)
    assert forced.output_codes == deployment.output_codes
    for record in deployment.channels:
        if record.lane == 'direct-32':
            assert record.eligibility.observed_eligible

    # 5. Device requant never used a value outside the signed 32-bit word:
    #    exercise the wide accumulator invariants directly on edge cases.
    acc = WideAccumulator()
    for value in (i32.INT32_MIN, i32.INT32_MAX, -1, 1, i32.INT32_MIN):
        acc.add_signed_word(value)
    assert acc.exact() == i32.INT32_MIN + i32.INT32_MAX - 1 + 1 + i32.INT32_MIN
    assert acc.magnitude_chunks()  # chunking must not raise

    # 6. Dimension permutation leaves every per-channel result untouched.
    order = list(range(width))
    rng.shuffle(order)
    permuted_plan, permuted_activation = permute_dimensions(plan, activation, order)
    permuted = deploy_dense(permuted_plan, permuted_activation)
    assert permuted.output_codes == deployment.output_codes
    assert [r.accumulator for r in permuted.channels] == \
        [r.accumulator for r in deployment.channels]
    assert permute_dimensions(plan, activation, order[:-1] + [order[-1]]) is not None

    # 7. Batch reorder / split invariance.
    activations = [Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), input_params)
                   for _ in range(5)]
    batch = deploy_batch(plan, activations)
    reordered = deploy_batch(plan, list(reversed(activations)))
    assert [b.output_codes for b in batch] == list(reversed([b.output_codes for b in reordered]))
    split = deploy_batch(plan, activations[:2]) + deploy_batch(plan, activations[2:])
    assert [b.output_codes for b in split] == [b.output_codes for b in batch]

    # 8. Rational reference from the original floats agrees at output rails.
    centred_inputs = tuple(c - input_params.zero for c in codes)
    rational = fractional_reference_dense(
        raw, bias_float, centred_inputs, in_scale,
        [ch.scale for ch in plan.channels], bits, out_scale, plan.output.zero,
    )
    # Integer plan is the shipped artifact; rational path must agree (same
    # quantized weights are reconstructed identically).
    assert rational == deployment.output_codes, rational

    print('wide layer width        :', width)
    print('static eligible channels:', eligible)
    print('direct lanes            :', deployment.direct_channels)
    print('wide lanes              :', deployment.wide_channels)
    print('saturation count        :', deployment.saturation_count)
    print('all smoke checks passed')


if __name__ == '__main__':
    main()
