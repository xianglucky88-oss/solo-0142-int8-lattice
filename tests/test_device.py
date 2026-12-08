"""Unit tests for the signed 32-bit-only deployment lane.

Runnable from the repository root with::

    python -m unittest discover -s tests -v

Everything here is standard-library ``unittest``; no third-party dependency is
introduced.
"""

import random
import unittest

from int8lattice import i32
from int8lattice.arithmetic import QMAX, QMIN
from int8lattice.bias import pack_bias
from int8lattice.device import (
    WideAccumulator,
    audited_deploy_dense,
    deploy_dense,
    mac_eligibility,
    naive_wrapped_dot,
)
from int8lattice.exact_reference import (
    deploy_batch,
    permute_dimensions,
    reference_dense,
)
from int8lattice.packed import DensePlan
from int8lattice.qparams import Quantization
from int8lattice.requant import Multiplier, apply as host_requant
from int8lattice.tensor import Tensor
from int8lattice.weights import WeightChannel, pack_weights


class I32PrimitiveTests(unittest.TestCase):
    def test_word_guard_rejects_out_of_range(self):
        with self.assertRaises(OverflowError):
            i32.word(i32.INT32_MAX + 1)
        with self.assertRaises(OverflowError):
            i32.word(i32.INT32_MIN - 1)
        self.assertEqual(i32.word(0), 0)

    def test_wrap_is_twos_complement(self):
        self.assertEqual(i32.wrap(1 << 31), i32.INT32_MIN)
        self.assertEqual(i32.wrap(-1), -1)
        self.assertEqual(i32.wrap((1 << 32) + 5), 5)

    def test_add_sub_neg_wrap(self):
        self.assertEqual(i32.add(i32.INT32_MAX, 1), i32.INT32_MIN)
        self.assertEqual(i32.sub(i32.INT32_MIN, 1), i32.INT32_MAX)
        self.assertEqual(i32.neg(i32.INT32_MIN), i32.INT32_MIN)

    def test_mul_exact_accepts_fit_and_rejects_overflow(self):
        self.assertEqual(i32.mul_exact(46340, 46340), 46340 * 46340)
        with self.assertRaises(OverflowError):
            i32.mul_exact(50000, 50000)

    def test_shifts_and_unsigned_compare(self):
        self.assertEqual(i32.sra(-8, 2), -2)
        self.assertEqual(i32.srl(-1, 31), 1)
        self.assertEqual(i32.shl(1, 30), 1 << 30)
        self.assertFalse(i32.unsigned_less(-1, 1))  # 0xFFFFFFFF > 0x01
        self.assertTrue(i32.unsigned_less(1, -1))

    def test_audit_records_ops_and_violations(self):
        with i32.DeviceAudit() as audit:
            i32.add(1, 2)
            i32.mul_exact(3, 4)
            with self.assertRaises(OverflowError):
                i32.word(1 << 40)
        self.assertEqual(audit.counts.get('add'), 1)
        self.assertEqual(audit.counts.get('mul_exact'), 1)
        self.assertEqual(audit.violations, 1)


class WideAccumulatorTests(unittest.TestCase):
    def test_random_legal_operands_match_python_sum(self):
        rng = random.Random(17)
        for _ in range(40):
            values = [rng.randint(-32768, 32767) for _ in range(50000)]
            acc = WideAccumulator()
            for value in values:
                acc.add_signed_word(value)
            self.assertEqual(acc.exact(), sum(values))

    def test_extreme_words_and_bias(self):
        acc = WideAccumulator()
        for value in (i32.INT32_MIN, i32.INT32_MAX, i32.INT32_MIN, 1, -1):
            acc.add_signed_word(value)
        self.assertEqual(acc.exact(), 2 * i32.INT32_MIN + i32.INT32_MAX)
        acc.add_bias(12345)
        self.assertEqual(acc.exact(), 2 * i32.INT32_MIN + i32.INT32_MAX + 12345)

    def test_magnitude_chunks_roundtrip(self):
        rng = random.Random(23)
        for _ in range(500):
            values = [rng.randint(-32768, 32767) for _ in range(20000)]
            acc = WideAccumulator()
            for value in values:
                acc.add_signed_word(value)
            chunks = acc.magnitude_chunks()
            rebuilt = sum(chunk << (15 * i) for i, chunk in enumerate(chunks))
            self.assertEqual(rebuilt, abs(acc.exact()))

    def test_negation_of_word_range(self):
        for value in (0, 1, -1, i32.INT32_MAX, i32.INT32_MIN):
            acc = WideAccumulator.from_word(value)
            hi, lo = acc.negated_words()
            self.assertEqual(WideAccumulator(hi, lo).exact(), -value)


class RequantizationParityTests(unittest.TestCase):
    def test_device_matches_unbounded_host_across_random_cases(self):
        rng = random.Random(99)
        for _ in range(3000):
            n = rng.randint(-(1 << 45), 1 << 45)
            hi = n >> 32
            lo = n & ((1 << 32) - 1)
            lo = lo - (1 << 32) if lo >> 31 else lo
            acc = WideAccumulator(hi, lo)
            mult = Multiplier(rng.randint(1, (1 << 31) - 1), rng.randint(-4, 45))
            zp = rng.choice((0, -2, 5, 127))
            dev, saturated, _ = device_requant(acc, mult, zero_point=zp)
            host_word = host_requant(((n, mult),)) + zp
            self.assertEqual(dev, min(QMAX, max(QMIN, host_word)))
            self.assertEqual(saturated, host_word < QMIN or host_word > QMAX)

    def test_ties_round_away_from_zero(self):
        for n, shift in ((1, 1), (3, 1), (-3, 1), (5, 2), (-5, 2)):
            acc = WideAccumulator.from_word(n)
            dev, _, _ = device_requant(acc, Multiplier(1, shift))
            self.assertEqual(dev, host_requant(((n, Multiplier(1, shift)),)))


def device_requant(accumulator, multiplier, zero_point=0):
    # Local import keeps the test table readable.
    from int8lattice.device import device_requant as impl
    return impl(accumulator, multiplier, zero_point=zero_point)


class MacEligibilityTests(unittest.TestCase):
    def test_int8_1024_eligible_int16_1024_not(self):
        width = 1024
        inputs = (127,) * width
        q8 = mac_eligibility(WeightChannel((127,) * width, 1.0, 8), inputs, 0)
        q16 = mac_eligibility(WeightChannel((32767,) * width, 1.0, 16), inputs, 0)
        self.assertTrue(q8.static_eligible)
        self.assertFalse(q16.static_eligible)
        self.assertGreater(q16.static_bound, i32.INT32_MAX)
        # The chosen max-magnitude inputs do overflow, so observed fails too.
        self.assertFalse(q16.observed_eligible)
        # A modest partial sum can stay in-word despite the failing static bound.
        q16_batch = mac_eligibility(
            WeightChannel((32767,) * width, 1.0, 16), inputs, 0,
            observed_sums=127 * 32767,
        )
        self.assertFalse(q16_batch.static_eligible)
        self.assertTrue(q16_batch.observed_eligible)


class DenseDeploymentTests(unittest.TestCase):
    def _plan(self, width, bits, seed):
        rng = random.Random(seed)
        raw = [tuple(rng.uniform(-1, 1) for _ in range(width)) for _ in range(len(bits))]
        packed = pack_weights(raw, bits)
        in_scale, out_scale = 0.0137, 0.05
        channels_in = Quantization(in_scale, 3)
        out = Quantization(out_scale, -2)
        biases = tuple(pack_bias(rng.uniform(-.2, .2), in_scale, ch.scale) for ch in packed)
        mults = tuple(Multiplier.from_ratio(in_scale * ch.scale / out_scale) for ch in packed)
        return DensePlan(packed, biases, out, mults), channels_in

    def test_wide_mixed_layer_matches_reference(self):
        width = 2048
        plan, params = self._plan(width, (8, 16, 8, 16), 5)
        rng = random.Random(11)
        activation = Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), params)
        reference = reference_dense(plan, activation)
        deployment, audit = audited_deploy_dense(plan, activation)
        self.assertEqual([r.accumulator for r in deployment.channels], list(reference['dots']))
        self.assertEqual(list(deployment.output_codes), list(reference['codes']))
        self.assertEqual(deployment.saturation_count, reference['saturation_count'])
        self.assertTrue(deployment.direct_channels and deployment.wide_channels)
        self.assertIn('mul_exact', audit)

    def test_overflowing_channel_wraps_naively_but_wide_lane_is_exact(self):
        width = 1024
        channel = WeightChannel((32767,) * width, 1.0, 16)
        plan = DensePlan((channel,), (0,), Quantization(1.0, 0), (Multiplier.from_ratio(1.0),))
        activation = Tensor((127,) * width, Quantization(1.0, 0))
        true_dot = 127 * 32767 * width
        self.assertGreater(true_dot, i32.INT32_MAX)
        wrapped = naive_wrapped_dot((127,) * width, channel.values, 0)
        self.assertEqual(wrapped, i32.wrap(true_dot))
        self.assertNotEqual(wrapped, true_dot)
        deployment = deploy_dense(plan, activation)
        self.assertEqual(deployment.channels[0].accumulator, true_dot)
        self.assertEqual(deployment.wide_channels, (0,))

    def test_permutation_and_batch_invariance(self):
        width = 1025
        plan, params = self._plan(width, (16, 8), 31)
        rng = random.Random(43)
        first = Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), params)
        order = list(range(width))
        rng.shuffle(order)
        perm_plan, perm_act = permute_dimensions(plan, first, order)
        self.assertEqual(deploy_dense(perm_plan, perm_act).output_codes,
                         deploy_dense(plan, first).output_codes)
        second = Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), params)
        batch = deploy_batch(plan, [first, second])
        flipped = deploy_batch(plan, [second, first])
        self.assertEqual([b.output_codes for b in batch],
                         [flipped[1].output_codes, flipped[0].output_codes])

    def test_force_wide_matches_direct_outputs(self):
        width = 1024
        plan, params = self._plan(width, (8, 16), 71)
        rng = random.Random(5)
        activation = Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), params)
        normal = deploy_dense(plan, activation)
        forced = deploy_dense(plan, activation, force_wide=True)
        self.assertEqual(forced.output_codes, normal.output_codes)
        self.assertEqual(forced.direct_channels, ())
        self.assertEqual(set(forced.wide_channels), set(range(2)))


if __name__ == '__main__':
    unittest.main()
