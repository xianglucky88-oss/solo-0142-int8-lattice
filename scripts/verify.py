import argparse
import json
import platform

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
    expect(ValueError, lambda: calibrate(graph, [(float('nan'), 0)]))
    expect(ValueError, lambda: calibrate(graph, []))
    return {'ranges': dict(first.ranges), 'samples': first.samples, 'order_invariant': True}


def compile_plan():
    graph, rows, plan = ready()
    channels = plan.instructions[0].kernel.channels
    assert channels[0].scale > channels[1].scale
    expect(ValueError, lambda: Graph(2, (('bad', Dense('input', ((1,),), (0,))),), 'bad'))
    expect(ValueError, lambda: Graph(2, (('bad', Add('input', 'later')),), 'bad'))
    calibration = calibrate(graph, rows)
    bad = replace(calibration, quantization={'input': plan.input_params})
    expect(ValueError, lambda: compile_graph(graph, bad))
    return {'instructions': [step.name for step in plan.instructions], 'weight_channel_scales': [c.scale for c in channels], 'invalid_plans_rejected': 3}


def execute():
    _, _, plan = ready()
    inputs, _ = quantize((0.5, -0.3), plan.input_params)
    result = predict(plan, inputs)
    assert result.output == predict(plan, (0.5, -0.3)).output
    assert result.output.values == (53, 46), result.output.values
    assert all(-128 <= code <= 127 for value in result.trace.values() for code in value.values)
    expect(ValueError, lambda: predict(plan, Tensor((0, 0), Quantization(1, 0))))
    expect(ValueError, lambda: predict(plan, [1]))
    return {'integer_output': list(result.output.values), 'decoded_output': result.output.real(), 'checked_operator_count': len(plan.instructions)}


def comparison():
    _, _, plan = ready()
    rows = ((-0.4, 0.6), (0.8, -0.3), (1.25, 0.35), (-0.7, 0.15))
    report = compare(plan, rows)
    assert report['output'].max_absolute < 0.025 and report['output'].values == 8
    expect(ValueError, lambda: compare(plan, []))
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


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}


def expect(error, operation):
    try:
        operation()
    except error as exc:
        return exc
    raise AssertionError(f'expected {error.__name__}')


def main():
    parser = argparse.ArgumentParser(description='Run bounded sample workflows against the production API')
    parser.add_argument('workflow', nargs='?', default='all', choices=('all', *WORKFLOWS))
    choice = parser.parse_args().workflow
    selected = WORKFLOWS if choice == 'all' else {choice: WORKFLOWS[choice]}
    report = {name: operation() for name, operation in selected.items()}
    print(json.dumps({'python': platform.python_version(), 'system': platform.system(),
                      'machine': platform.machine(), 'workflows': report}, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
