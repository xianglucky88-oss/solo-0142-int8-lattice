import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict, replace
from int8lattice import Add, Dense, Graph, Tensor, calibrate, compare, compile_graph, predict
from int8lattice.fixtures import representative_rows, residual_graph
from int8lattice.qparams import Quantization
from int8lattice.requant import Multiplier, apply
from int8lattice.tensor import quantize


def ready():
    graph = residual_graph()
    rows = representative_rows()
    return graph, rows, compile_graph(graph, calibrate(graph, rows))


def calibration():
    graph, rows, _ = ready()
    first, second = calibrate(graph, rows), calibrate(graph, reversed(rows))
    assert first.quantization == second.quantization
    assert all(lo <= 0 <= hi for lo, hi in first.ranges.values())
    with TestCase().assertRaises(ValueError):
        calibrate(graph, [(float('nan'), 0)])
    with TestCase().assertRaises(ValueError):
        calibrate(graph, [])
    return {'ranges': dict(first.ranges), 'samples': first.samples, 'order_invariant': True}


def compile_plan():
    graph, rows, plan = ready()
    channels = plan.instructions[0].kernel.channels
    assert channels[0].scale > channels[1].scale
    with TestCase().assertRaises(ValueError):
        Graph(2, (('bad', Dense('input', ((1,),), (0,))),), 'bad')
    with TestCase().assertRaises(ValueError):
        Graph(2, (('bad', Add('input', 'later')),), 'bad')
    calibration = calibrate(graph, rows)
    bad = replace(calibration, quantization={'input': plan.input_params})
    with TestCase().assertRaises(ValueError):
        compile_graph(graph, bad)
    return {'instructions': [step.name for step in plan.instructions], 'weight_channel_scales': [c.scale for c in channels], 'invalid_plans_rejected': 3}


def execute():
    _, _, plan = ready()
    inputs, _ = quantize((0.5, -0.3), plan.input_params)
    result = predict(plan, inputs)
    assert result.output == predict(plan, (0.5, -0.3)).output
    assert result.output.values == (53, 46), result.output.values
    assert all(-128 <= code <= 127 for value in result.trace.values() for code in value.values)
    with TestCase().assertRaises(ValueError):
        predict(plan, Tensor((0, 0), Quantization(1, 0)))
    with TestCase().assertRaises(ValueError):
        predict(plan, [1])
    return {'integer_output': list(result.output.values), 'decoded_output': result.output.real(), 'checked_operator_count': len(plan.instructions)}


def comparison():
    _, _, plan = ready()
    rows = ((-0.4, 0.6), (0.8, -0.3), (1.25, 0.35), (-0.7, 0.15))
    report = compare(plan, rows)
    assert report['output'].max_absolute < 0.025 and report['output'].values == 8
    with TestCase().assertRaises(ValueError):
        compare(plan, [])
    return {name: asdict(error) for name, error in report.items()}


def saturate():
    _, _, plan = ready()
    result = predict(plan, (20, -20))
    half = Multiplier.from_ratio(0.5)
    assert [apply(((value, half),)) for value in (-3, -1, 1, 3)] == [-2, -1, 1, 2]
    assert apply(((1, half), (-1, half))) == 0
    assert result.trace['input'].values == (127, -128) and result.saturation['input'] == 2
    assert result.saturation['main'] == 1
    return {'saturated_per_node': dict(result.saturation), 'half_ties': [-2, -1, 1, 2], 'signed_rails': list(result.trace['input'].values)}


def precision_fixture():
    from int8lattice import Cohort

    graph = residual_graph()
    calibration = calibrate(graph, representative_rows())
    cohorts = (Cohort('nominal', ((0.5, -0.3), (1., -2.)), 0.1),
               Cohort('shift', ((-1.3, -1.9),), 0.0066))
    return graph, calibration, cohorts


def deployment_budget():
    from int8lattice import select_precision

    graph, calibration, cohorts = precision_fixture()
    smallest = select_precision(graph, calibration, cohorts, byte_budget=8)
    choices = select_precision(graph, calibration, cohorts, byte_budget=10)
    assert smallest.selected.layout.promoted == () and len(smallest.alternatives) == 1
    assert len(choices.alternatives) == 5
    assert len(choices.weight_payload()) == choices.selected.layout.payload_bytes <= 10
    with TestCase().assertRaises(ValueError):
        select_precision(graph, calibration, cohorts, byte_budget=7)
    return {'payload_bytes': len(choices.weight_payload()), 'candidates': len(choices.alternatives)}


def precision_lowering():
    graph, calibration, _ = precision_fixture()
    mixed = compile_graph(graph, calibration, weight_bits={('main', 0): 16})
    ordinary = compile_graph(graph, calibration)
    from int8lattice.precision_layout import encode_weights

    assert len(encode_weights(mixed)) == len(encode_weights(ordinary)) + 2
    from int8lattice.reference import reference_trace

    sample = (-1.3, -1.9)
    expected = reference_trace(graph, sample)[graph.output]
    error = [max(abs(a-b) for a, b in zip(predict(plan, sample).output.real(), expected, strict=True))
             for plan in (ordinary, mixed)]
    assert error[1] < error[0]
    return {'int8_error': error[0], 'mixed_error': error[1], 'extra_payload_bytes': 2}



def cohort_ranking():
    from int8lattice import select_precision

    graph, calibration, cohorts = precision_fixture()
    selection = select_precision(graph, calibration, cohorts, byte_budget=12)
    assert len(selection.alternatives) == 11
    assert selection.selected.passed and selection.selected.layout.promoted
    assert selection.selected == min(selection.alternatives, key=lambda item: item.rank())
    assert selection.audit(tuple(reversed(cohorts))) == tuple(reversed(selection.selected.cohorts))
    return {'selected_channels': selection.selected.layout.promoted,
            'competing_worst_errors': sorted({max(x.maximum_error for x in item.cohorts) for item in selection.alternatives})}


def frozen_drift():
    from int8lattice import Cohort, select_precision

    graph, calibration, cohorts = precision_fixture()
    selection = select_precision(graph, calibration, cohorts, byte_budget=10)
    payload = selection.weight_payload()
    shifted = selection.audit([Cohort('unseen', ((120., -90.),), .01, 0.0)])
    assert not shifted[0].passed and selection.weight_payload() == payload
    return {'shift_error': shifted[0].maximum_error, 'payload_unchanged': True}


def search_limit():
    from int8lattice import select_precision

    graph, calibration, cohorts = precision_fixture()
    with TestCase().assertRaises(ValueError):
        select_precision(graph, calibration, cohorts, byte_budget=16, max_layouts=3)
    with TestCase().assertRaises(ValueError):
        select_precision(graph, calibration, (cohorts[0], cohorts[0]), byte_budget=8)
    return {'unbounded_search_rejected': True, 'duplicate_cohort_rejected': True}


def expert_window():
    """Multi-expert window routing, shared capacity, calibration and fusion."""
    import random
    from int8lattice import (ExpertAllocationError, ExpertMeter,
                              assign_experts, best_assignment_bruteforce,
                              calibrate_experts, compile_experts,
                              predict_expert_window)
    from int8lattice.dense import run_dense
    from int8lattice.experts import gate_code_matrix
    from int8lattice.float_ops import apply_float
    from int8lattice.fixtures import (expert_bank, expert_calibration_capacities,
                                      expert_gate, expert_window_capacities,
                                      expert_window_rows, representative_rows)

    bank = expert_bank()
    rows = representative_rows()
    gate_graph = Graph(2, (('gate', expert_gate()),), 'gate')
    from int8lattice.calibration import calibrate as calibrate_graph
    gate_params = calibrate_graph(gate_graph, rows).quantization['gate']
    cal_gates, _ = gate_code_matrix(expert_gate(), rows, gate_params)

    # --- allocation contract: optimum, tie break, global capacities --------
    routing_cases = [
        ([[2, 1, 1]], (1, 1, 1), ((0, 1),), 3),
        ([[0, 1, 2]], (1, 1, 1), ((1, 2),), 3),
        ([[0, 0, 0], [0, 0, 0]], (1, 1, 2), ((0, 2), (1, 2)), 0),
        ([[2, 1, 1], [0, 0, 0]], (2, 2, 2), ((0, 1), (0, 1)), 3),
        ([[1, 2, 3], [3, 1, 2]], (2, 2, 2), ((1, 2), (0, 2)), 10),
    ]
    for codes, caps, want_pairs, want_score in routing_cases:
        assignment = assign_experts(codes, caps)
        assert assignment.pairs == want_pairs, (codes, assignment.pairs)
        assert assignment.score == want_score, (codes, assignment.score)
        brute = best_assignment_bruteforce(codes, caps)
        assert (assignment.pairs, assignment.score, assignment.counts) == \
               (brute.pairs, brute.score, brute.counts)

    rng = random.Random(20261208)
    cross_checks = 0
    for _ in range(120):
        n = rng.randint(1, 5)
        e = rng.randint(2, 4)
        codes = [[rng.randint(-6, 6) for _ in range(e)] for _ in range(n)]
        caps = [rng.randint(0, n * 2) for _ in range(e)]
        try:
            got = assign_experts(codes, caps)
        except ExpertAllocationError:
            with TestCase().assertRaises(ExpertAllocationError):
                best_assignment_bruteforce(codes, caps)
            continue
        brute = best_assignment_bruteforce(codes, caps)
        assert got.pairs == brute.pairs and got.score == brute.score
        cross_checks += 1

    # --- calibration routes calibration rows with the same rule ------------
    cal_caps = expert_calibration_capacities()
    calibration = calibrate_experts(bank, rows, cal_gates, cal_caps)
    assert calibration.assignment.counts == cal_caps == (5, 5, 4)
    assert all(count > 0 for count in calibration.assignment.counts)
    assert set(calibration.quantization) == {
        'input', 'output', 'skip', 'expert:0', 'expert:1', 'expert:2'}

    artifact = compile_experts(bank, calibration)
    expert_scales = [plan.output.scale for plan in artifact.expert_plans]
    assert len(set(expert_scales)) == bank.expert_count
    assert artifact.input_params == calibration.quantization['input']

    mixed = compile_experts(bank, calibration,
                            weight_bits={0: 16, (1, 0): 16, 'skip': 16})
    assert all(channel.bits == 16 for channel in mixed.expert_plans[0].channels)
    assert [channel.bits for channel in mixed.expert_plans[1].channels] == [16, 8]
    assert all(channel.bits == 16 for channel in mixed.skip_plan.channels)

    # --- missing calibration rows must block publication --------------------
    silent_gates = tuple((10, 9, -100) for _ in rows)
    with TestCase().assertRaises(ValueError) as missing:
        calibrate_experts(bank, rows, silent_gates, (7, 7, 7))
    assert 'no calibration rows' in str(missing.exception)
    with TestCase().assertRaises(ExpertAllocationError):
        calibrate_experts(bank, rows, cal_gates, (1, 1, 1))

    # --- window execution and the exact fusion contract --------------------
    window_rows = expert_window_rows()
    window_gates, _ = gate_code_matrix(expert_gate(), window_rows, gate_params)
    window_caps = expert_window_capacities()
    meter = ExpertMeter()
    result = predict_expert_window(artifact, window_rows, window_gates,
                                   window_caps, meter=meter)
    assert result.assignment.counts == window_caps == (3, 3, 2)
    assert result.expert_computations == 2 * len(window_rows) == 8
    assert meter.as_dict() == {'rows': 4, 'expert_computations': 8,
                               'skip_computations': 4}
    assert all(-128 <= code <= 127 for row in result.codes for code in row)

    # Independent oracle: quantized expert reals, mean + skip real, one
    # existing rounding/saturation pass.
    expected_codes = []
    for index, row in enumerate(window_rows):
        source, _ = quantize(row, artifact.input_params)
        first, second = result.assignment.pairs[index]
        left, _ = run_dense(artifact.expert_plans[first], source)
        right, _ = run_dense(artifact.expert_plans[second], source)
        skip, _ = run_dense(artifact.skip_plan, source)
        left_real, right_real, skip_real = left.real(), right.real(), skip.real()
        fused = tuple((left_real[c] + right_real[c]) / 2.0 + skip_real[c]
                      for c in range(bank.output_width))
        expected, _ = quantize(fused, artifact.output_params)
        expected_codes.append(expected.values)
    assert tuple(expected_codes) == result.codes

    # Splitting execution into batches must not move the assignment or codes.
    for batch_size in (1, 2, 3, 4):
        batched = predict_expert_window(artifact, window_rows, window_gates,
                                        window_caps, batch_size=batch_size)
        assert batched.codes == result.codes
        assert batched.assignment.pairs == result.assignment.pairs
        assert dict(batched.saturation) == dict(result.saturation)
        assert batched.expert_computations == 8

    # Infeasible whole window: rejection, zero expert metering.
    zero_meter = ExpertMeter()
    with TestCase().assertRaises(ExpertAllocationError) as rejected:
        predict_expert_window(artifact, window_rows, window_gates, (2, 2, 1),
                              meter=zero_meter)
    assert rejected.exception.expert_computations == 0
    assert zero_meter.as_dict() == {'rows': 0, 'expert_computations': 0,
                                    'skip_computations': 0}

    # Evidence versus the unquantized fused float reference.
    float_max_error = 0.0
    for index, row in enumerate(window_rows):
        expert_outputs = [apply_float(op, {'input': tuple(row)})
                         for op in bank.experts]
        skip_output = apply_float(bank.skip, {'input': tuple(row)})
        first, second = result.assignment.pairs[index]
        reference = tuple(
            (expert_outputs[first][c] + expert_outputs[second][c]) / 2.0
            + skip_output[c] for c in range(bank.output_width))
        actual = result.outputs[index].real()
        float_max_error = max(float_max_error,
                              max(abs(a - b) for a, b in zip(actual, reference, strict=True)))

    return {
        'routing_cases': [{'codes': codes, 'capacities': caps,
                           'pairs': [list(p) for p in want], 'score': score}
                          for codes, caps, want, score in routing_cases],
        'bruteforce_crosschecks': cross_checks,
        'calibration_pairs': [list(p) for p in calibration.assignment.pairs],
        'calibration_counts': list(calibration.assignment.counts),
        'expert_output_scales': expert_scales,
        'mixed_precision_channel_bits': [
            [c.bits for c in mixed.expert_plans[e].channels]
            for e in range(bank.expert_count)] + [[c.bits for c in mixed.skip_plan.channels]],
        'window_pairs': [list(p) for p in result.assignment.pairs],
        'integer_codes': [list(row) for row in result.codes],
        'decoded_output': [[round(value, 6) for value in tensor.real()]
                           for tensor in result.outputs],
        'expert_computations': result.expert_computations,
        'saturation': dict(result.saturation),
        'batch_invariant': True,
        'rejected_window_meter_zero': True,
        'missing_calibration_rows_rejected': True,
        'infeasible_calibration_rejected': True,
        'float_reference_max_error': float_max_error,
    }


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}
WORKFLOWS.update(budget=deployment_budget, lowering=precision_lowering, ranking=cohort_ranking,
                 drift=frozen_drift, search=search_limit, experts=expert_window)


def verification_report(workflow):
    environment = dict(python=platform.python_version(), system=platform.system(), machine=platform.machine())
    if workflow != 'all':
        return dict(environment, workflows={workflow: WORKFLOWS[workflow]()})
    return dict(environment, workflows={label: case() for label, case in WORKFLOWS.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate numerical evidence for compiled quantization plans')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    parser.add_argument('--output', type=argparse.FileType('w'), help='write deployment verification as JSON')
    cli = parser.parse_args()
    evidence = json.dumps(verification_report(cli.workflow), indent=2)
    if cli.output is None:
        print(evidence)
    else:
        with cli.output:
            cli.output.write(evidence + '\n')
