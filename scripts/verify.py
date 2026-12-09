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


def distributed_fleet():
    """同一个编译版本分片到多台设备：确认接收、故障退出、同版替换续跑、逐值一致。"""
    import gc
    from int8lattice.distributed import (
        Device,
        DistributedCluster,
        InputCollector,
        ResultNotReady,
        VersionMismatch,
        WireTransport,
        auto_partition,
        build_partition,
        deploy,
        predict_distributed,
        shard_from_nodes,
    )

    graph, rows, plan = ready()
    # 覆盖常规样本与强饱和样本，使 input/main/... 各节点都可能产生饱和计数。
    cases = tuple(rows) + ((20.0, -20.0), (120.0, -90.0), (-128.0, 127.0), (0.5, -0.3))
    input_ids = tuple(100 + index for index in range(len(cases)))
    expected = [predict(plan, sample) for sample in cases]

    assignment = {'main': 'device-a', 'gate': 'device-a',
                  'skip': 'device-b', 'output': 'device-b'}
    partition = build_partition(plan, assignment)
    assert partition.shard_ids == ('device-a', 'device-b')
    device_a = Device(partition.shard('device-a'))
    device_b = Device(partition.shard('device-b'))

    # 每台设备运行时只持有自己承担的算子和参数，且内核与单设备版本是同一对象。
    plan_instructions = {step.name: step for step in plan.instructions}
    assert device_a.nodes == ('main', 'gate')
    assert device_b.nodes == ('skip', 'output')
    assert device_a.shard.instruction('main').kernel is plan_instructions['main'].kernel
    assert device_b.shard.instruction('output').kernel is plan_instructions['output'].kernel
    assert not hasattr(device_a, 'plan') and not hasattr(device_b, 'plan')
    assert shard_from_nodes(plan, ('main',), 'solo').nodes == ('main',)

    cluster = DistributedCluster(plan, partition, devices=(device_a, device_b))
    version_id = cluster.version.id
    assert cluster.version.fingerprint == build_partition(plan, assignment).version.fingerprint

    # 采集端确认接收整批后释放自己的输入副本；控制面保留归一化整数码。
    collector = InputCollector(cluster, name='field-collector')
    batch_rows = [tuple(sample) for sample in cases]
    receipt = collector.submit('dist-batch-1', batch_rows, input_ids=input_ids)
    assert receipt.count == len(cases) and receipt.input_ids == input_ids
    del batch_rows
    gc.collect()
    assert collector.released_inputs == len(cases)
    assert len(cluster.batch('dist-batch-1')) == len(cases)

    # 处理到编号 103（第 4 条）时，device-b 在 skip 节点上退出。
    crashed_id = input_ids[3]
    device_b.crash_on(input_id=crashed_id, node='skip')
    first = cluster.process_batch('dist-batch-1')
    assert first.halted and first.completed == 3, first.as_dict()
    assert first.pending_ids[0] == crashed_id
    for index in range(3):
        got = cluster.result('dist-batch-1', input_ids[index])
        assert got.output.values == expected[index].output.values
        assert dict(got.saturation) == dict(expected[index].saturation)
    with TestCase().assertRaises(ResultNotReady):
        cluster.result('dist-batch-1', crashed_id)

    # 旧设备已退出且尚无替换：续跑仍停在同一分片，已确认结果不丢。
    still_down = cluster.process_batch('dist-batch-1')
    assert still_down.halted and still_down.completed == 3

    # 同版替换设备接入（同一内容指纹、同一分片编号），原批继续交付未完成输入。
    replacement = Device(partition.shard('device-b'), device_id='device-b-replacement')
    assert replacement.version_fingerprint == cluster.version.fingerprint
    previous = cluster.replace_device(replacement, old=device_b)
    assert previous is device_b and not device_b.alive and replacement.alive
    second = cluster.process_batch('dist-batch-1')
    assert not second.halted and second.completed == len(cases), second.as_dict()

    # 每条完成输入的整数输出与各节点实际饱和计数与单设备完全一致。
    observed = []
    for index, (input_id, oracle) in enumerate(zip(input_ids, expected, strict=True)):
        got = cluster.result('dist-batch-1', input_id)
        assert got.output.values == oracle.output.values, (input_id, got.output.values, oracle.output.values)
        assert dict(got.saturation) == dict(oracle.saturation), (input_id, dict(got.saturation), dict(oracle.saturation))
        assert dict(got.trace) == dict(oracle.trace)
        observed.append({'input_id': input_id,
                         'integer_output': list(got.output.values),
                         'saturation_per_node': dict(got.saturation)})
    # 崩溃那条输入确实由替换设备重新交付了 skip 与 output。
    assert any(call == (crashed_id, 'skip') for call in replacement.call_log)
    assert any(call == (crashed_id, 'output') for call in replacement.call_log)

    # 不同版本的设备不得接入同一集群。
    other_plan = compile_graph(graph, calibrate(graph, ((0.0, 0.0), (1.0, 1.0))))
    wrong = Device(build_partition(other_plan, assignment).shard('device-b'))
    with TestCase().assertRaises(VersionMismatch):
        cluster.register(wrong)

    # 无损序列化边界 + 自动三分片分区，结果同样逐值一致。
    wire_cluster = deploy(plan, device_count=3, transport=WireTransport())
    assert len(wire_cluster.partition.shards) == 3
    wire_ids = tuple(range(700, 700 + len(cases)))
    wire_cluster.submit_batch('dist-wire', cases, input_ids=wire_ids)
    wire_progress = wire_cluster.process_batch('dist-wire')
    assert not wire_progress.halted, wire_progress.as_dict()
    for index, input_id in enumerate(wire_ids):
        got = wire_cluster.result('dist-wire', input_id)
        assert got.output.values == expected[index].output.values
        assert dict(got.saturation) == dict(expected[index].saturation)

    # 单函数入口在显式两设备分区上的快乐路径。
    one_shot = predict_distributed(plan, cases[:4], assignment=assignment)
    assert [item.output.values for item in one_shot] == [expected[i].output.values for i in range(4)]

    # 分区契约拒绝错覆盖/未知节点。
    with TestCase().assertRaises(ValueError):
        build_partition(plan, {'main': 'a', 'gate': 'a'})
    with TestCase().assertRaises(ValueError):
        auto_partition(plan, device_count=99)

    return {
        'version_id': version_id,
        'partition': {shard.id: list(shard.nodes) for shard in partition.shards},
        'devices_hold_only_their_nodes': True,
        'batch_id': receipt.batch_id,
        'inputs_accepted': len(cases),
        'collector_released_after_ack': collector.released_inputs == len(cases),
        'completed_before_device_exit': first.completed,
        'crashed_input_id': crashed_id,
        'replacement_device': replacement.device_id,
        'completed_after_recovery': second.completed,
        'inputs_exactly_match_single_device': len(observed),
        'wrong_version_rejected': True,
        'wire_boundary_and_auto_partition_match': True,
        'per_input': observed,
    }


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}
WORKFLOWS.update(budget=deployment_budget, lowering=precision_lowering, ranking=cohort_ranking,
                 drift=frozen_drift, search=search_limit, distributed=distributed_fleet)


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
