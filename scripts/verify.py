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


def mac_qualification():
    """Per-output-channel direct-MAC eligibility on an int32-only target."""
    from int8lattice import mac_eligibility
    from int8lattice.device import i32
    from int8lattice.weights import WeightChannel

    width = 1024
    inputs = tuple(127 for _ in range(width))
    int8_channel = WeightChannel(tuple(127 for _ in range(width)), 1.0, 8)
    int16_channel = WeightChannel(tuple(32767 for _ in range(width)), 1.0, 16)
    q8 = mac_eligibility(int8_channel, inputs, 0, channel_index=0)
    q16 = mac_eligibility(int16_channel, inputs, 0, channel_index=1)
    assert q8.static_eligible and q8.static_bound <= i32.INT32_MAX
    assert not q16.static_eligible and q16.static_bound > i32.INT32_MAX
    assert q8.word_capacity == i32.INT32_MAX
    # A small actual batch can stay in range even when the static bound fails.
    wide_static = WeightChannel(tuple(32767 for _ in range(1024)), 1.0, 16)
    q16_small = mac_eligibility(
        wide_static, (127, 1) + (0,) * 1022, 0, channel_index=0,
        observed_sums=127 * 32767 + 32767,
    )
    assert not q16_small.static_eligible and q16_small.observed_eligible
    return {
        'word_capacity': i32.INT32_MAX,
        'int8_static_bound': q8.static_bound,
        'int16_static_bound': q16.static_bound,
        'int8_direct_eligible': q8.static_eligible,
        'int16_direct_eligible': q16.static_eligible,
        'int16_batch_only_eligible': q16_small.observed_eligible,
    }


def wide_deployment():
    """Wide mixed-precision layer: exact reference, lanes and invariance."""
    import random
    from int8lattice import (
        Quantization, deploy_batch, deploy_dense, naive_wrapped_dot,
        permute_dimensions, reference_dense,
    )
    from int8lattice.device import i32
    from int8lattice.tensor import Tensor
    from scripts.device_smoke import _adversarial_overflow_plan, make_wide_plan

    width = 2048
    plan, input_params, *_ = make_wide_plan(width)
    rng = random.Random(11)
    activation = Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), input_params)
    reference = reference_dense(plan, activation)
    deployment = deploy_dense(plan, activation)
    assert [r.accumulator for r in deployment.channels] == list(reference['dots'])
    assert list(deployment.output_codes) == list(reference['codes'])
    assert deployment.saturation_count == reference['saturation_count']
    assert deployment.direct_channels and deployment.wide_channels

    # Deterministic overflow: the naive word lane wraps, the wide lane is exact.
    adv_plan, adv_inputs, true_dot = _adversarial_overflow_plan(1024)
    adv_activation = Tensor(tuple(adv_inputs), Quantization(1.0, 0))
    adv_deploy = deploy_dense(adv_plan, adv_activation)
    wrapped = naive_wrapped_dot(tuple(adv_inputs), adv_plan.channels[0].values, 0)
    assert wrapped == i32.wrap(true_dot) and wrapped != true_dot
    assert adv_deploy.channels[0].accumulator == true_dot
    assert adv_deploy.output_codes == reference_dense(adv_plan, adv_activation)['codes']

    # Dimension permutation and batch reorder/split invariance.
    order = list(range(width))
    rng.shuffle(order)
    permuted_plan, permuted_activation = permute_dimensions(plan, activation, order)
    assert deploy_dense(permuted_plan, permuted_activation).output_codes == deployment.output_codes
    activations = [Tensor(tuple(rng.randint(-128, 127) for _ in range(width)), input_params)
                   for _ in range(4)]
    batch = deploy_batch(plan, activations)
    reordered = deploy_batch(plan, list(reversed(activations)))
    assert [b.output_codes for b in batch] == list(reversed([b.output_codes for b in reordered]))
    split = deploy_batch(plan, activations[:1]) + deploy_batch(plan, activations[1:])
    assert [b.output_codes for b in split] == [b.output_codes for b in batch]

    # End-to-end: a real mixed-precision compiled graph must give the same
    # Dense output on the int32 device as the host prediction, with an
    # explicit audit of executed device operations and zero word violations.
    from int8lattice import audited_deploy_dense, calibrate, compile_graph, predict
    from int8lattice.fixtures import residual_graph, representative_rows
    from int8lattice.packed import DensePlan
    from int8lattice.tensor import quantize
    graph = residual_graph()
    calibration = calibrate(graph, representative_rows())
    compiled = compile_graph(graph, calibration,
                             weight_bits={('main', 0): 16, ('skip', 1): 16})
    source, _ = quantize((0.5, -0.3), compiled.input_params)
    dense = next(item for item in compiled.instructions if isinstance(item.kernel, DensePlan))
    graph_deploy, audit = audited_deploy_dense(dense.kernel, source)
    assert graph_deploy.output_codes == predict(compiled, (0.5, -0.3)).trace[dense.name].values
    assert audit and all(count > 0 for count in audit.values())
    return {
        'input_width': width,
        'direct_channels': list(deployment.direct_channels),
        'wide_channels': list(deployment.wide_channels),
        'overflow_dot_product': true_dot,
        'naive_word_wrapped_to': wrapped,
        'wide_lane_exact': adv_deploy.channels[0].accumulator == true_dot,
        'saturation_count': deployment.saturation_count,
        'permutation_invariant': True,
        'batch_invariant': True,
        'graph_device_matches_host': True,
        'device_operations': audit,
        'word_violations': 0,
    }


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}
WORKFLOWS.update(budget=deployment_budget, lowering=precision_lowering, ranking=cohort_ranking,
                 drift=frozen_drift, search=search_limit,
                 mac=mac_qualification, wide=wide_deployment)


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
