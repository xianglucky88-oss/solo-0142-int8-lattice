import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict, replace
from int8lattice import Add, Dense, Graph, ReLU, Tensor, calibrate, compare, compile_graph, predict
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


def feature_quantization():
    from int8lattice import integer_codes, integer_manifest, predict_many, reference_predict
    from int8lattice.deployment import saturation_counts
    from int8lattice.feature_params import FeatureQuantization
    from int8lattice.fixtures import weak_signal_graph, weak_signal_rows
    from int8lattice.reference import reference_trace

    graph = weak_signal_graph()
    rows = weak_signal_rows()
    nodes = ['input', *(name for name, _ in graph.nodes)]

    per_tensor = compile_graph(graph, calibrate(graph, rows))
    feature_cal = calibrate(graph, rows, feature_nodes=nodes)
    per_feature = compile_graph(graph, feature_cal)

    # Every per-feature range contains zero and is independent; constant-zero features infer.
    widths = dict(graph.widths)
    for name in nodes:
        params = feature_cal.quantization[name]
        assert isinstance(params, FeatureQuantization) and params.width == widths[name]
        assert all(scale > 0 for scale in params.scales)
        assert all(-128 <= zero <= 127 for zero in params.zeros)
        for low, high in feature_cal.feature_ranges[name]:
            assert low <= 0.0 <= high

    # Calibration is order and batching invariant.
    reordered = calibrate(graph, tuple(reversed(rows)), feature_nodes=nodes)
    assert reordered.quantization == feature_cal.quantization
    assert reordered.feature_ranges == feature_cal.feature_ranges

    # Independent exact integer reference agrees node by node on every sample.
    for row in rows:
        runtime = predict(per_feature, row)
        exact = reference_predict(per_feature, row)
        for node in runtime.trace:
            assert exact[node].values == runtime.trace[node].values

    # Alignment by index: results are immune to input order and batch splitting.
    indexed = tuple(predict(per_feature, row).output.values for row in rows)
    assert tuple(item.output.values for item in predict_many(per_feature, rows)) == indexed
    order = (3, 0, 5, 1, 6, 2, 4)
    shuffled = [predict(per_feature, rows[i]).output.values for i in order]
    assert shuffled == [indexed[i] for i in order]

    # Published artifact is integer-only and exposes per-node codes and saturation counts.
    manifest = integer_manifest(per_feature)
    probe = predict(per_feature, rows[0])
    codes, counts = integer_codes(probe), saturation_counts(probe)
    assert set(codes) == set(counts) == {'input', *(name for name, _ in graph.nodes)}
    assert all(isinstance(code, int) and -128 <= code <= 127 for vector in codes.values() for code in vector)
    from int8lattice.precision_layout import encode_weights
    assert manifest['weight_payload_bytes'] == len(encode_weights(per_feature)) > 0
    assert all(node['kernel']['output']['mode'] == 'per_feature' for node in manifest['nodes'])

    # Strong features interfere but the output never saturates; weak signal stays separable.
    assert sum(predict(plan, row).saturation['output'] for plan in (per_tensor, per_feature) for row in rows) == 0
    pair_a, pair_b = (5.0, -5.0, 0.05, -0.05), (5.0, -5.0, -0.05, 0.05)
    weak_codes = (predict(per_feature, pair_a).output.values, predict(per_feature, pair_b).output.values)
    assert weak_codes[0] != weak_codes[1]

    def weak_error(plan):
        return max(abs(reference_trace(graph, row)['output'][1]
                       - predict(plan, row).output.real()[1]) for row in rows)

    tensor_error, feature_error = weak_error(per_tensor), weak_error(per_feature)
    assert feature_error < tensor_error

    # Default per-tensor mode remains bit-exact against the published baseline.
    _, _, default_plan = ready()
    assert predict(default_plan, (0.5, -0.3)).output.values == (53, 46)
    return {
        'input_scales_per_tensor': per_tensor.input_params.scale,
        'input_scales_per_feature': list(per_feature.input_params.scales),
        'weak_channel_max_abs_error_per_tensor': tensor_error,
        'weak_channel_max_abs_error_per_feature': feature_error,
        'weak_signal_separable': True,
        'output_saturation_total': 0,
        'manifest_nodes': [node['name'] for node in manifest['nodes']],
        'per_node_saturation': counts,
    }


def constant_zero_feature():
    from int8lattice import reference_predict
    from int8lattice.fixtures import representative_rows

    graph = Graph(3, (
        ('dense', Dense('input', ((0.5, 0.0, -0.2), (0.0, 0.0, 0.7)), (0.1, 0.0))),
        ('relu', ReLU('dense')),
    ), 'relu')
    samples = ((1.0, 0.0, 2.0), (-1.0, 0.0, 1.5), (0.5, 0.0, -1.0), (0.0, 0.0, 0.0))
    calibration = calibrate(graph, samples, feature_nodes=('input', 'dense', 'relu'))
    zero_scale, zero_zero = calibration.quantization['input'].scales[1], calibration.quantization['input'].zeros[1]
    assert zero_scale == 1.0 and zero_zero == 0
    plan = compile_graph(graph, calibration)
    for row in samples:
        prediction = predict(plan, row)
        exact = reference_predict(plan, row)
        for node in prediction.trace:
            assert exact[node].values == prediction.trace[node].values
    return {'constant_zero_scale': zero_scale, 'constant_zero_zero_point': zero_zero,
            'inference_output': list(predict(plan, samples[0]).output.values)}


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}
WORKFLOWS.update(budget=deployment_budget, lowering=precision_lowering, ranking=cohort_ranking,
                 drift=frozen_drift, search=search_limit, feature=feature_quantization,
                 zero_feature=constant_zero_feature)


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
