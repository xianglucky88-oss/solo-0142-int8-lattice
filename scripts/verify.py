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


def stream_fixture():
    from int8lattice import Conv1D, compile_conv
    from int8lattice.qparams import from_range

    spec = Conv1D((((0.6, -0.4), (0.1, 0.2), (-0.3, 0.5)),
                   ((0.04, 0.1), (-0.2, 0.3), (0.25, -0.15))),
                  (0.03, -0.02), dilation=2, stride=3)
    samples = [((i * 7 % 13 - 6) * 0.31 + 0.4, (i * 5 % 11 - 5) * 0.27 - 0.2) for i in range(40)]
    for i in range(28, 40):
        samples[i] = (samples[i][0] * 1.8, samples[i][1] * 1.8)
    samples[35] = (30.0, -30.0)

    def conv_at(n):
        out = []
        for ch in range(2):
            acc = spec.bias[ch]
            for k in range(3):
                m = n - (2 - k) * 2
                for i in range(2):
                    acc += samples[m][i] * spec.weights[ch][k][i] if m >= 0 else 0.0
            out.append(acc)
        return out

    convs, adds = [], []
    for n in range(0, 28, 3):
        conv = conv_at(n)
        convs.extend(conv)
        adds.extend(conv[i] + samples[n][i] for i in range(2))
    flat = [value for sample in samples[:28] for value in sample]
    plan = compile_conv(spec, from_range(min(flat), max(flat)),
                        from_range(min(convs), max(convs)),
                        from_range(min(adds), max(adds)))
    return plan, samples


def stream():
    from int8lattice import Conv1D, compile_conv, open_stream, run_sequence
    from int8lattice.accumulators import dot
    from int8lattice.requant import apply as rescale
    from int8lattice.saturation import bound

    plan, samples = stream_fixture()
    assert plan.receptive_field == 5 and plan.spec.channels_in == 2
    reference = run_sequence(plan, samples)
    assert len(reference.outputs) == 14 and reference.saturated > 0

    for size in (1, 2, 3, 5, 7, 16, 40):
        stream = open_stream(plan)
        delivered, clipped = [], 0
        for i in range(0, len(samples), size):
            chunk = stream.push(samples[i:i + size])
            delivered.extend(chunk.outputs)
            clipped += chunk.saturated
            assert stream.buffered <= plan.receptive_field
        assert tuple(delivered) == reference.outputs and clipped == reference.saturated
        assert (stream.received, stream.emitted, stream.buffered) == (40, 14, 5)

    stream, delivered, clipped, index = open_stream(plan), [], 0, 0
    for cut in (1, 4, 2, 9, 3, 1, 6, 14):
        chunk = stream.push(samples[index:index + cut])
        delivered.extend(chunk.outputs)
        clipped += chunk.saturated
        index += cut
    assert index == 40 and tuple(delivered) == reference.outputs and clipped == reference.saturated

    other = [(-a, b) for a, b in samples]
    first, second = open_stream(plan), open_stream(plan)
    left, right = [], []
    for i in range(0, 40, 3):
        left.extend(first.push(samples[i:i + 3]).outputs)
        right.extend(second.push(other[i:i + 3]).outputs)
    assert tuple(left) == reference.outputs
    assert tuple(right) == run_sequence(plan, other).outputs

    quantized = [quantize(sample, plan.input)[0].values for sample in samples]
    for record in reference.outputs:
        n = record.sample
        assert n == record.position * 3
        assert set(record.nodes) == {'conv', 'residual', 'add'}
        assert record.nodes['conv'].samples == (n - 4, n - 2, n)
        assert record.nodes['residual'].samples == record.nodes['add'].samples == (n,)
        assert record.nodes['residual'].codes == quantized[n]
        assert record.nodes['residual'].saturated == 0
        assert record.output == Tensor(record.nodes['add'].codes, plan.output)

    def manual(record):
        n = record.sample
        conv = []
        for channel, bias, scale in zip(plan.channels, plan.bias, plan.scales):
            acc = bias
            for k, m in enumerate((n - 4, n - 2, n)):
                for i in range(2):
                    acc += (quantized[m][i] - plan.input.zero) * channel.values[k * 2 + i] if m >= 0 else 0
            conv.append(rescale(((acc, scale),)) + plan.convolution.zero)
        conv_codes, conv_saturated = bound(conv)
        add = [rescale(((a - plan.convolution.zero, plan.left), (b - plan.input.zero, plan.right))) + plan.output.zero
               for a, b in zip(conv_codes, quantized[n])]
        add_codes, add_saturated = bound(add)
        assert record.nodes['conv'].codes == conv_codes and record.nodes['conv'].saturated == conv_saturated
        assert record.nodes['add'].codes == add_codes and record.nodes['add'].saturated == add_saturated

    manual(reference.outputs[0])
    manual(reference.outputs[3])
    manual(reference.outputs[-1])
    assert reference.outputs[0].nodes['conv'].samples == (-4, -2, 0)
    assert plan.input.zero != 0
    assert quantize((0.0, 0.0), plan.input)[0].values == (plan.input.zero,) * 2

    conv_saturated = sum(record.nodes['conv'].saturated for record in reference.outputs)
    add_saturated = sum(record.nodes['add'].saturated for record in reference.outputs)
    assert conv_saturated > 0 and add_saturated > 0

    tensors = [quantize(sample, plan.input)[0] for sample in samples]
    chunk = open_stream(plan).push(tensors)
    assert chunk.outputs == reference.outputs and chunk.saturated == 0

    stream = open_stream(plan)
    assert stream.push(()).outputs == ()
    assert len(stream.push(samples[:1]).outputs) == 1
    quiet = stream.push(samples[1:3])
    assert quiet.outputs == () and quiet.saturated == 0
    assert stream.push(samples[3:]).outputs == reference.outputs[1:]

    stream = open_stream(plan)
    for i in range(1000):
        stream.push([(0.01 * (i % 7), -0.02 * (i % 5))])
        assert stream.buffered <= plan.receptive_field
    assert (stream.received, stream.emitted, stream.buffered) == (1000, 334, 5)
    resident = stream.buffered

    plain = Conv1D((((0.5, -0.2), (0.1, 0.4)), ((0.3, 0.1), (-0.2, 0.2)), ((0.05, 0.2), (0.1, -0.1))),
                   (0.01, 0.0, -0.02), dilation=2, stride=2, residual=False)
    plain_plan = compile_conv(plain, Quantization(0.02, -5), Quantization(0.05, 3))
    plain_reference = run_sequence(plain_plan, samples)
    assert all(set(record.nodes) == {'conv'} for record in plain_reference.outputs)
    assert all(record.output == Tensor(record.nodes['conv'].codes, plain_plan.convolution) for record in plain_reference.outputs)
    stream = open_stream(plain_plan)
    delivered = []
    for i in range(0, 40, 6):
        delivered.extend(stream.push(samples[i:i + 6]).outputs)
    assert tuple(delivered) == plain_reference.outputs

    with TestCase().assertRaises(ValueError):
        open_stream(plan).push([Tensor((0, 0), Quantization(1, 0))])
    with TestCase().assertRaises(ValueError):
        open_stream(plan).push([(1.0, 2.0, 3.0)])
    with TestCase().assertRaises(ValueError):
        open_stream(plan).push([(float('nan'), 0.0)])
    with TestCase().assertRaises(ValueError):
        Conv1D((((0.1,),),), (0.0,), dilation=0)
    with TestCase().assertRaises(ValueError):
        Conv1D((((0.1,),),), (0.0,), stride=0)
    with TestCase().assertRaises(ValueError):
        Conv1D((((0.1, 0.2),),), (0.0,))
    with TestCase().assertRaises(ValueError):
        compile_conv(plan.spec, Quantization(0.02, -5), Quantization(0.05, 3))
    return {'positions': len(reference.outputs), 'granularities_checked': 7,
            'first_window': reference.outputs[0].nodes['conv'].samples,
            'conv_saturated': conv_saturated, 'add_saturated': add_saturated,
            'input_saturated': reference.saturated, 'receptive_field': plan.receptive_field,
            'resident_samples_after_1000': resident, 'interleaved_independent': True}


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}
WORKFLOWS.update(budget=deployment_budget, lowering=precision_lowering, ranking=cohort_ranking,
                 drift=frozen_drift, search=search_limit, stream=stream)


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
