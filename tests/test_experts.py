"""Spec-level checks for the multi-expert INT8 residual window feature.

Run with:  python3 -B -m unittest discover -s tests -v
"""

import random
import unittest
from unittest.mock import patch

import int8lattice as il
from int8lattice import (
    ExpertAllocationError,
    ExpertAssignment,
    ExpertBank,
    ExpertMeter,
    Expert,
    Tensor,
    assign_experts,
    best_assignment_bruteforce,
    calibrate_experts,
    compile_experts,
    execute_expert_window,
    predict_expert_window,
    publish_experts,
)
from int8lattice.dense import run_dense
from int8lattice.fixtures import (
    expert_bank,
    expert_calibration_capacities,
    expert_gate,
    expert_window_capacities,
    expert_window_rows,
    representative_rows,
    residual_graph,
)
from int8lattice.calibration import calibrate
from int8lattice.graph import Graph
from int8lattice.experts import gate_code_matrix
from int8lattice.qparams import Quantization
from int8lattice.tensor import quantize


class RoutingContractTests(unittest.TestCase):
    def test_each_row_gets_two_distinct_canonical_experts(self):
        assignment = assign_experts([[3, 1, 2]], (2, 2, 2))
        # Pair scores: (0,1)=4, (0,2)=5, (1,2)=3 -> (0,2).
        self.assertEqual(assignment.pairs, ((0, 2),))
        self.assertEqual(assignment.score, 5)
        for first, second in assignment.pairs:
            self.assertLess(first, second)
            self.assertNotEqual(first, second)
        self.assertEqual(assignment.expert_computations, 2)

    def test_maximises_gate_code_sum(self):
        assignment = assign_experts([[0, 1, 2]], (1, 1, 1))
        self.assertEqual(assignment.pairs, ((1, 2),))
        self.assertEqual(assignment.score, 3)

    def test_tie_breaks_to_lexicographically_smallest_pair_sequence(self):
        # Pairs (0,1) and (0,2) both score 3; (0,1) is lex smaller.
        assignment = assign_experts([[2, 1, 1]], (1, 1, 1))
        self.assertEqual(assignment.pairs, ((0, 1),))
        # Prefix-level tie across two rows.
        assignment = assign_experts([[2, 1, 1], [0, 0, 0]], (2, 2, 2))
        self.assertEqual(assignment.pairs, ((0, 1), (0, 1)))

    def test_global_capacities_shape_the_lex_tie_break(self):
        # Exact seat totals force pairs {(0,2),(1,2)}; row 0 takes (0,2).
        assignment = assign_experts([[0, 0, 0], [0, 0, 0]], (1, 1, 2))
        self.assertEqual(assignment.pairs, ((0, 2), (1, 2)))
        self.assertEqual(assignment.counts, (1, 1, 2))

    def test_scalar_capacity_applies_to_every_expert(self):
        assignment = assign_experts([[1, 2], [3, 4]], 2)
        self.assertEqual(assignment.capacities, (2, 2))
        self.assertTrue(all(count <= 2 for count in assignment.counts))

    def test_infeasible_window_rejected_with_zero_meter(self):
        with self.assertRaises(ExpertAllocationError) as ctx:
            assign_experts([[1, 2, 3], [4, 5, 6]], (1, 1, 1))
        self.assertEqual(ctx.exception.expert_computations, 0)
        self.assertEqual(ctx.exception.window_size, 2)
        # E=2 with one expert capped at zero cannot route distinct experts.
        with self.assertRaises(ExpertAllocationError):
            assign_experts([[1, 2], [3, 4]], (2, 0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            assign_experts((), (1, 1))
        with self.assertRaises(ValueError):
            assign_experts([[1]], (1,))
        with self.assertRaises(ValueError):
            assign_experts([[1, 2], [3]], (1, 1))
        with self.assertRaises(ValueError):
            assign_experts([[1.0, 2]], (1, 1))
        with self.assertRaises(ValueError):
            assign_experts([[1, 2]], (1, -1))
        with self.assertRaises(ValueError):
            assign_experts([[1, 2]], (1, 1, 1))

    def test_dp_matches_exhaustive_oracle(self):
        rng = random.Random(424242)
        feasible = 0
        for _ in range(400):
            n = rng.randint(1, 5)
            e = rng.randint(2, 4)
            codes = [[rng.randint(-8, 8) for _ in range(e)] for _ in range(n)]
            caps = [rng.randint(0, n * 2) for _ in range(e)]
            try:
                dp = assign_experts(codes, caps)
            except ExpertAllocationError:
                with self.assertRaises(ExpertAllocationError):
                    best_assignment_bruteforce(codes, caps)
                continue
            brute = best_assignment_bruteforce(codes, caps)
            self.assertEqual(dp.pairs, brute.pairs)
            self.assertEqual(dp.score, brute.score)
            self.assertEqual(dp.counts, brute.counts)
            feasible += 1
        self.assertGreater(feasible, 100)


class ExpertBankTests(unittest.TestCase):
    def test_requires_two_experts_and_matching_shapes(self):
        dense = lambda w, b: il.Dense('input', w, b)  # noqa: E731
        with self.assertRaises(ValueError):
            ExpertBank(2, (dense(((1, 2),), (0,)),), dense(((1, 2),), (0,)))
        with self.assertRaises(ValueError):
            ExpertBank(2, (dense(((1,),), (0,)), dense(((1, 2),), (0,))),
                       dense(((1, 2),), (0,)))
        with self.assertRaises(ValueError):
            ExpertBank(2, (dense(((1, 2),), (0,)), dense(((1, 2),), (0,))),
                       dense(((1,),), (0,)))

    def test_accepts_expert_specs_and_dense_ops(self):
        bank = ExpertBank(
            1,
            (Expert(((2.0,),), (0.0,), name='a'),
             il.Dense('input', ((-1.0,),), (0.5,))),
            Expert(((1.0,),), (0.0,)))
        self.assertEqual(bank.expert_count, 2)
        self.assertEqual(bank.output_width, 1)
        self.assertIsInstance(bank.experts[0], il.Dense)


class CalibrationTests(unittest.TestCase):
    def _hand_bank(self):
        return ExpertBank(
            1,
            (il.Dense('input', ((2.0,),), (0.0,)),
             il.Dense('input', ((-1.0,),), (0.5,))),
            il.Dense('input', ((1.0,),), (0.0,)))

    def test_ranges_come_from_assigned_float_reference_rows(self):
        bank = self._hand_bank()
        rows = ((0.0,), (1.0,), (2.0,))
        gates = ((0, 0), (0, 0), (0, 0))  # E=2 -> every row uses (0,1)
        calibration = calibrate_experts(bank, rows, gates, (3, 3))
        self.assertEqual(calibration.assignment.pairs, ((0, 1),) * 3)
        # expert 0: f=2x -> {0,2,4}; expert 1: f=-x+0.5 -> {0.5,-0.5,-1.5}
        self.assertEqual(calibration.ranges['expert:0'], (0.0, 4.0))
        self.assertEqual(calibration.ranges['expert:1'], (-1.5, 0.5))
        # fused = ((2x) + (-x+0.5))/2 + x -> 0.25, 1.75, 3.25
        self.assertEqual(calibration.ranges['output'], (0.0, 3.25))
        for name, params in calibration.quantization.items():
            self.assertIsInstance(params, Quantization)
            self.assertGreater(params.scale, 0)

    def test_same_rule_used_for_calibration_partition(self):
        bank = expert_bank()
        rows = representative_rows()
        gate_graph = Graph(2, (('gate', expert_gate()),), 'gate')
        gate_params = calibrate(gate_graph, rows).quantization['gate']
        gates, _ = gate_code_matrix(expert_gate(), rows, gate_params)
        caps = expert_calibration_capacities()
        calibration = calibrate_experts(bank, rows, gates, caps)
        self.assertEqual(calibration.assignment, assign_experts(gates, caps))

    def test_expert_without_calibration_rows_blocks_publication(self):
        bank = expert_bank()
        rows = representative_rows()
        silent = tuple((10, 9, -100) for _ in rows)
        with self.assertRaises(ValueError) as ctx:
            calibrate_experts(bank, rows, silent, (7, 7, 7))
        self.assertIn('no calibration rows', str(ctx.exception))
        # The one-shot publisher must refuse as well.
        with self.assertRaises(ValueError):
            publish_experts(bank, rows, silent, (7, 7, 7))

    def test_empty_and_misaligned_calibration_rejected(self):
        bank = self._hand_bank()
        with self.assertRaises(ValueError):
            calibrate_experts(bank, (), (), (2, 2))
        with self.assertRaises(ValueError):
            calibrate_experts(bank, ((0.0,),), ((0, 0), (1, 1)), (2, 2))

    def test_calibration_below_capacity_is_rejected_as_window(self):
        bank = expert_bank()
        rows = representative_rows()
        gates = tuple((i, i + 1, i + 2) for i in range(len(rows)))
        with self.assertRaises(ExpertAllocationError):
            calibrate_experts(bank, rows, gates, (1, 1, 1))


class FusionContractTests(unittest.TestCase):
    def test_fusion_is_real_mean_plus_skip_then_single_quantize(self):
        """Stub the existing expert kernels to pin the new fusion arithmetic."""
        bank = ExpertBank(
            1,
            (il.Dense('input', ((1.0,),), (0.0,)),
             il.Dense('input', ((1.0,),), (0.0,))),
            il.Dense('input', ((1.0,),), (0.0,)))
        input_params = Quantization(1.0, 0)
        output_params = Quantization(1.0, 0)
        artifact = il.ExpertArtifact(
            bank=bank, input_params=input_params, output_params=output_params,
            expert_plans=('plan0', 'plan1'), skip_plan='skip',
            capacities=(4, 4))
        assignment = ExpertAssignment(
            pairs=((0, 1),) * 4, score=0, counts=(4, 4), capacities=(4, 4))
        q1 = Quantization(1.0, 0)
        qh = Quantization(0.5, 0)
        qt = Quantization(0.1, 0)
        scripted = [
            # row 0: (10 + 20)/2 + 4 = 19 -> code 19
            (Tensor((10,), q1), 0), (Tensor((20,), q1), 0), (Tensor((4,), q1), 0),
            # row 1: mean 0 + skip real +0.5 -> tie away from zero -> +1
            (Tensor((0,), q1), 0), (Tensor((0,), q1), 0), (Tensor((1,), qh), 0),
            # row 2: mean 120 + skip real 7.6 = 127.6 -> round 128 -> saturate 127
            (Tensor((120,), q1), 0), (Tensor((120,), q1), 0), (Tensor((76,), qt), 0),
            # row 3: fused -0.5 -> tie away from zero -> -1
            (Tensor((0,), q1), 0), (Tensor((0,), q1), 0), (Tensor((-1,), qh), 0),
        ]
        calls = []

        def fake_run_dense(plan, source):
            calls.append((plan, source.values))
            return scripted.pop(0)

        meter = ExpertMeter()
        with patch('int8lattice.experts.run_dense', side_effect=fake_run_dense):
            result = execute_expert_window(
                artifact, ((0.0,), (1.0,), (2.0,), (3.0,)), assignment,
                meter=meter)

        self.assertEqual(result.codes, ((19,), (1,), (127,), (-1,)))
        self.assertEqual(result.saturation['output'], 1)
        self.assertEqual(meter.expert_computations, 8)
        self.assertEqual(meter.skip_computations, 4)
        self.assertEqual(len(calls), 12)  # two experts + one skip per row
        # The stubbed expert tensors' decoded reals drove the fusion.
        self.assertEqual(result.outputs[0].real(), (19.0,))

    def test_window_oracle_matches_library_kernels(self):
        bank = expert_bank()
        rows = representative_rows()
        gate_graph = Graph(2, (('gate', expert_gate()),), 'gate')
        gate_params = calibrate(gate_graph, rows).quantization['gate']
        cal_gates, _ = gate_code_matrix(expert_gate(), rows, gate_params)
        artifact = compile_experts(
            bank, calibrate_experts(bank, rows, cal_gates,
                                    expert_calibration_capacities()))
        window_rows = expert_window_rows()
        window_gates, _ = gate_code_matrix(expert_gate(), window_rows, gate_params)
        caps = expert_window_capacities()
        result = predict_expert_window(artifact, window_rows, window_gates, caps)

        expected = []
        for index, row in enumerate(window_rows):
            source, _ = quantize(row, artifact.input_params)
            first, second = result.assignment.pairs[index]
            left, _ = run_dense(artifact.expert_plans[first], source)
            right, _ = run_dense(artifact.expert_plans[second], source)
            skip, _ = run_dense(artifact.skip_plan, source)
            fused = tuple(
                (left.real()[c] + right.real()[c]) / 2.0 + skip.real()[c]
                for c in range(bank.output_width))
            codes, _ = quantize(fused, artifact.output_params)
            expected.append(codes.values)
        self.assertEqual(tuple(expected), result.codes)

    def test_batching_does_not_change_assignment_or_output(self):
        bank = expert_bank()
        rows = representative_rows()
        gate_graph = Graph(2, (('gate', expert_gate()),), 'gate')
        gate_params = calibrate(gate_graph, rows).quantization['gate']
        cal_gates, _ = gate_code_matrix(expert_gate(), rows, gate_params)
        artifact = publish_experts(bank, rows, cal_gates,
                                   expert_calibration_capacities())
        window_rows = expert_window_rows()
        window_gates, _ = gate_code_matrix(expert_gate(), window_rows, gate_params)
        caps = expert_window_capacities()
        baseline = predict_expert_window(artifact, window_rows, window_gates, caps)
        for batch_size in (1, 2, 3, 4, 7):
            batched = predict_expert_window(
                artifact, window_rows, window_gates, caps, batch_size=batch_size)
            self.assertEqual(batched.codes, baseline.codes)
            self.assertEqual(batched.assignment.pairs, baseline.assignment.pairs)
            self.assertEqual(dict(batched.saturation), dict(baseline.saturation))

    def test_infeasible_window_raises_and_meter_stays_zero(self):
        bank = expert_bank()
        rows = representative_rows()
        cal_gates, _ = gate_code_matrix(expert_gate(), rows,
                                        calibrate(Graph(2, (('gate', expert_gate()),), 'gate'),
                                                  rows).quantization['gate'])
        artifact = publish_experts(bank, rows, cal_gates,
                                   expert_calibration_capacities())
        window_rows = expert_window_rows()
        window_gates = tuple((1, 2, 3) for _ in window_rows)
        meter = ExpertMeter()
        with self.assertRaises(ExpertAllocationError) as ctx:
            predict_expert_window(artifact, window_rows, window_gates,
                                  (2, 2, 1), meter=meter)
        self.assertEqual(ctx.exception.expert_computations, 0)
        self.assertEqual(meter.expert_computations, 0)
        self.assertEqual(meter.rows, 0)

    def test_prequantized_tensor_rows_are_accepted(self):
        bank = expert_bank()
        rows = representative_rows()
        gate_graph = Graph(2, (('gate', expert_gate()),), 'gate')
        gate_params = calibrate(gate_graph, rows).quantization['gate']
        cal_gates, _ = gate_code_matrix(expert_gate(), rows, gate_params)
        artifact = publish_experts(bank, rows, cal_gates,
                                   expert_calibration_capacities())
        row = expert_window_rows()[0]
        tensor, _ = quantize(row, artifact.input_params)
        gates = ((1, 2, 3),)
        result = predict_expert_window(artifact, [tensor], gates, (1, 1, 1))
        self.assertEqual(len(result.outputs), 1)
        with self.assertRaises(ValueError):
            predict_expert_window(
                artifact, [Tensor((0, 0), Quantization(1, 0))], gates, (1, 1, 1))


class RegressionAndSurfaceTests(unittest.TestCase):
    def test_legacy_single_row_predict_unchanged(self):
        graph = residual_graph()
        rows = representative_rows()
        from int8lattice import compile_graph
        plan = compile_graph(graph, calibrate(graph, rows))
        prediction = il.predict(plan, (0.5, -0.3))
        self.assertEqual(prediction.output.values, (53, 46))

    def test_public_api_and_facade_modules(self):
        for name in ('assign_experts', 'ExpertAssignment', 'ExpertAllocationError',
                     'ExpertBank', 'Expert', 'ExpertArtifact', 'ExpertCalibration',
                     'ExpertMeter', 'ExpertWindowPrediction', 'calibrate_experts',
                     'compile_experts', 'publish_experts',
                     'predict_expert_window', 'execute_expert_window',
                     'gate_code_matrix'):
            self.assertTrue(hasattr(il, name), name)
        import int8lattice.routing as routing
        import int8lattice.moe as moe
        self.assertIs(routing.assign_experts, assign_experts)
        self.assertIs(moe.predict_expert_window, predict_expert_window)
        self.assertIs(moe.compile_experts, compile_experts)


if __name__ == '__main__':
    unittest.main()
