"""Randomized differential testing of the int32-only deployment lane.

For every trial this builds a packed Dense kernel with a random width (some
>= 1024), a random mix of INT8/INT16 weight channels, random zero point, bias
and requantization codes, then asserts the device deployment is element-wise
identical to the independent infinite-precision reference, including exact
biased dot products and saturation counts.  It also re-checks dimension
permutation and batch reorder invariance on every trial.
"""

import random

from int8lattice.bias import pack_bias
from int8lattice.device import deploy_dense
from int8lattice.exact_reference import deploy_batch, permute_dimensions, reference_dense
from int8lattice.packed import DensePlan
from int8lattice.qparams import Quantization
from int8lattice.requant import Multiplier
from int8lattice.tensor import Tensor
from int8lattice.weights import pack_weights


def one_trial(rng):
    width = rng.choice((1, 2, 7, 33, 257, 1024, 1025, 2048))
    channels = rng.randint(1, 5)
    raw = [tuple(rng.uniform(-2.0, 2.0) for _ in range(width)) for _ in range(channels)]
    bits = tuple(rng.choice((8, 16)) for _ in range(channels))
    packed = pack_weights(raw, bits)
    in_scale = rng.choice((0.007, 0.0137, 0.1, 1.0))
    out_scale = rng.choice((0.02, 0.05, 0.3, 1.0))
    zero = rng.choice((0, -12, 7, 64, -64))
    out_zero = rng.choice((0, -2, 3, 100))
    input_params = Quantization(in_scale, zero)
    output_params = Quantization(out_scale, out_zero)
    biases = tuple(pack_bias(rng.uniform(-0.5, 0.5), in_scale, ch.scale) for ch in packed)
    multipliers = tuple(Multiplier.from_ratio(in_scale * ch.scale / out_scale) for ch in packed)
    plan = DensePlan(packed, biases, output_params, multipliers)
    codes = tuple(rng.randint(-128, 127) for _ in range(width))
    activation = Tensor(codes, input_params)

    reference = reference_dense(plan, activation)
    deployment = deploy_dense(plan, activation)
    assert [r.accumulator for r in deployment.channels] == list(reference['dots'])
    assert list(deployment.output_codes) == list(reference['codes'])
    assert deployment.saturation_count == reference['saturation_count']
    for record in deployment.channels:
        assert record.weight_bits in (8, 16)
        assert record.lane in ('direct-32', 'wide-2x32')
        if record.lane == 'direct-32':
            assert record.eligibility.static_eligible
        else:
            assert not record.eligibility.static_eligible

    # Permutation invariance with a fresh random ordering.
    order = list(range(width))
    rng.shuffle(order)
    perm_plan, perm_act = permute_dimensions(plan, activation, order)
    perm_deploy = deploy_dense(perm_plan, perm_act)
    assert perm_deploy.output_codes == deployment.output_codes
    assert [r.accumulator for r in perm_deploy.channels] == \
        [r.accumulator for r in deployment.channels]

    # Batch reorder invariance with a second distinct sample.
    second = Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), input_params)
    batch = deploy_batch(plan, [activation, second])
    flipped = deploy_batch(plan, [second, activation])
    assert [b.output_codes for b in batch] == [flipped[1].output_codes, flipped[0].output_codes]
    return width, bits, deployment.direct_channels, deployment.wide_channels


def main(trials=60):
    rng = random.Random(2026)
    saw_wide = saw_direct = saw_overflow = False
    for _ in range(trials):
        width, bits, direct, wide = one_trial(rng)
        saw_wide |= bool(wide)
        saw_direct |= bool(direct)
        saw_overflow |= width >= 1024 and bool(wide)
    assert saw_wide and saw_direct and saw_overflow, (saw_wide, saw_direct, saw_overflow)
    print(f'trials={trials} wide_lanes_seen={saw_wide} direct_lanes_seen={saw_direct} '
          f'overflowing_wide_layers_seen={saw_overflow}')
    print('randomized differential tests passed')


if __name__ == '__main__':
    main()
