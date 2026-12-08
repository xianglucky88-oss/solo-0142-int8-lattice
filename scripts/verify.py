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


def deploy_plans():
    """Base plan plus a two-channel revision: one channel swaps bit width, the
    other residual branch changes codes, bias and rescale multiplier."""
    from int8lattice import ChannelPatch, replace_channels

    graph, rows, plan = ready()
    donor = compile_graph(graph, calibrate(graph, rows), weight_bits={('main', 0): 16})
    kernel = donor.instructions[0].kernel
    wide = ChannelPatch(kernel.channels[0].values, 16, kernel.channels[0].scale,
                        kernel.bias[0], kernel.scales[0])
    skip = plan.instructions[2].kernel
    shifted = tuple(max(-127, min(127, code + 1)) for code in skip.channels[1].values)
    other = ChannelPatch(shifted, 8, skip.channels[1].scale, skip.bias[1] + 5, skip.scales[1])
    revised = replace_channels(plan, {('main', 0): wide, ('skip', 1): other})
    return plan, revised


def assert_serves(service, plan, sample=(0.5, -0.3)):
    from int8lattice import plan_version

    served = service.predict(sample)
    direct = predict(plan, sample)
    assert served.version == service.version == plan_version(plan)
    assert served.output.values == direct.output.values
    assert {name: tensor.values for name, tensor in served.trace.items()} == \
        {name: tensor.values for name, tensor in direct.trace.items()}
    assert dict(served.saturation) == dict(direct.saturation)
    return served


def deploy_install():
    import os
    import tempfile
    from int8lattice import (AlreadyInstalled, CorruptPackage, DeployService, NotInstalled,
                             package_initial)
    from int8lattice.precision_layout import encode_weights

    _, _, plan = ready()
    payload = len(encode_weights(plan))
    with tempfile.TemporaryDirectory() as tmp:
        package = os.path.join(tmp, 'base.i8lp')
        receipt = package_initial(plan, package)
        assert receipt.payload_bytes == payload
        assert receipt.package_bytes == os.path.getsize(package)
        assert receipt.package_bytes <= int(1.1 * payload) + 4 * 1024 * 1024
        again = os.path.join(tmp, 'again.i8lp')
        assert package_initial(plan, again).version == receipt.version
        service = DeployService(os.path.join(tmp, 'svc'))
        installed = service.install(package)
        assert installed.version == receipt.version == service.version
        assert not os.path.exists(package), 'install moves the package into the service directory'
        served = assert_serves(service, plan)
        assert served.output.values == (53, 46)
        assert served.quantization['output'] == plan.instructions[-1].kernel.output
        with TestCase().assertRaises(AlreadyInstalled):
            service.install(again)
        raw = bytearray(open(again, 'rb').read())
        raw[-1] ^= 0xFF
        with open(again, 'wb') as stream:
            stream.write(bytes(raw))
        other = DeployService(os.path.join(tmp, 'other'))
        with TestCase().assertRaises(CorruptPackage):
            other.install(again)
        with TestCase().assertRaises(NotInstalled):
            other.predict((0.5, -0.3))
        assert_serves(service, plan)
        service.close()
        other.close()
        return {'version': receipt.version, 'package_bytes': receipt.package_bytes,
                'payload_bytes': payload, 'served_nodes': len(served.trace),
                'corrupt_initial_rejected': True, 'reinstall_rejected': True}


def deploy_update():
    import os
    import tempfile
    from int8lattice import BaseMismatch, DeployService, package_initial, package_update, plan_version

    plan, revised = deploy_plans()
    with tempfile.TemporaryDirectory() as tmp:
        service = DeployService(os.path.join(tmp, 'svc'))
        package = os.path.join(tmp, 'base.i8lp')
        package_initial(plan, package)
        service.install(package)
        base_version = service.version
        assert_serves(service, plan)
        update = os.path.join(tmp, 'update.i8lu')
        receipt = package_update(plan, revised, update)
        assert receipt.channels == (('main', 0), ('skip', 1))
        assert receipt.package_bytes <= 64 * 1024
        applied = service.update(update)
        assert applied.version == receipt.target_version == service.version != base_version
        assert applied.base_version == base_version
        assert_serves(service, revised)
        service.close()
        restarted = DeployService(os.path.join(tmp, 'svc'))
        assert restarted.version == plan_version(revised), 'acknowledged update must survive restart'
        assert_serves(restarted, revised)
        with TestCase().assertRaises(BaseMismatch):
            restarted.update(update)
        restarted.close()
        return {'base_version': base_version, 'version': applied.version,
                'channels': list(map(list, receipt.channels)), 'package_bytes': receipt.package_bytes,
                'persisted_across_restart': True}


def deploy_guard():
    import os
    import tempfile
    from int8lattice import (BaseMismatch, CorruptPackage, DeployService, package_initial,
                             package_update)

    plan, revised = deploy_plans()
    with tempfile.TemporaryDirectory() as tmp:
        service = DeployService(os.path.join(tmp, 'svc'))
        package = os.path.join(tmp, 'base.i8lp')
        package_initial(plan, package)
        service.install(package)
        version = service.version
        update = os.path.join(tmp, 'update.i8lu')
        package_update(plan, revised, update)
        raw = open(update, 'rb').read()
        rejected = 0
        for label, blob in (
                ('body', raw[:-1] + bytes([raw[-1] ^ 0xFF])),
                ('header', bytes([raw[0] ^ 0xFF]) + raw[1:]),
                ('truncated', raw[:140])):
            forged = os.path.join(tmp, f'{label}.i8lu')
            with open(forged, 'wb') as stream:
                stream.write(blob)
            with TestCase().assertRaises(CorruptPackage):
                service.update(forged)
            rejected += 1
        wrong_base = os.path.join(tmp, 'wrong.i8lu')
        package_update(revised, plan, wrong_base)
        with TestCase().assertRaises(BaseMismatch):
            service.update(wrong_base)
        rejected += 1
        assert service.version == version
        assert_serves(service, plan)
        service.close()
        return {'rejected_packages': rejected, 'service_version_unchanged': True}


def deploy_recover():
    import os
    import tempfile
    from int8lattice import DeployService, NotInstalled, package_initial, package_update, plan_version

    plan, revised = deploy_plans()
    target = plan_version(revised)
    with tempfile.TemporaryDirectory() as tmp:
        # Learn the exact delta bytes from a completed update.
        reference = DeployService(os.path.join(tmp, 'reference'))
        package = os.path.join(tmp, 'ref.i8lp')
        package_initial(plan, package)
        reference.install(package)
        update = os.path.join(tmp, 'update.i8lu')
        package_update(plan, revised, update)
        base_length = os.path.getsize(os.path.join(tmp, 'reference', 'artifact.bin'))
        reference.update(update)
        with open(os.path.join(tmp, 'reference', 'artifact.bin'), 'rb') as stream:
            stream.seek(base_length)
            delta = stream.read()
        reference.close()

        def staged(name):
            directory = os.path.join(tmp, name)
            service = DeployService(directory)
            clone = os.path.join(tmp, f'{name}.i8lp')
            package_initial(plan, clone)
            service.install(clone)
            service.close()
            return directory

        # Crash after journaling but before the delta was appended.
        before = staged('before')
        with open(os.path.join(before, 'journal.bin'), 'wb') as stream:
            stream.write(delta)
        recovered = DeployService(before)
        assert recovered.version == target
        assert_serves(recovered, revised)
        assert not os.path.exists(os.path.join(before, 'journal.bin'))
        recovered.close()

        # Crash while the delta was being appended.
        mid = staged('mid')
        with open(os.path.join(mid, 'journal.bin'), 'wb') as stream:
            stream.write(delta)
        with open(os.path.join(mid, 'artifact.bin'), 'r+b') as stream:
            stream.seek(0, os.SEEK_END)
            stream.write(delta[:len(delta) // 2])
        recovered = DeployService(mid)
        assert recovered.version == target
        assert_serves(recovered, revised)
        recovered.close()

        # Crash after the commit marker: the stale journal is discarded.
        committed = staged('committed')
        service = DeployService(committed)
        service.update(update)
        service.close()
        with open(os.path.join(committed, 'journal.bin'), 'wb') as stream:
            stream.write(delta)
        recovered = DeployService(committed)
        assert recovered.version == target
        assert not os.path.exists(os.path.join(committed, 'journal.bin'))
        assert_serves(recovered, revised)
        recovered.close()

        # Interrupted initial install leaves no service behind.
        empty = os.path.join(tmp, 'empty')
        os.makedirs(empty)
        package_initial(plan, update + '.tmp')
        os.replace(update + '.tmp', os.path.join(empty, 'artifact.bin'))
        recovered = DeployService(empty)
        with TestCase().assertRaises(NotInstalled):
            recovered.predict((0.5, -0.3))
        assert not os.path.exists(os.path.join(empty, 'artifact.bin'))
        recovered.close()
        return {'recovered_version': target, 'scenarios': 4}


def deploy_concurrent():
    import os
    import tempfile
    import threading
    from int8lattice import DeployService, package_initial, package_update, plan_version

    plan, revised = deploy_plans()
    versions = plan_version(plan), plan_version(revised)
    samples = ((0.5, -0.3), (-0.4, 0.6), (0.8, -0.3), (1.25, 0.35))
    expected = {versions[0]: [predict(plan, sample) for sample in samples],
                versions[1]: [predict(revised, sample) for sample in samples]}
    with tempfile.TemporaryDirectory() as tmp:
        service = DeployService(os.path.join(tmp, 'svc'))
        package = os.path.join(tmp, 'base.i8lp')
        package_initial(plan, package)
        service.install(package)
        update = os.path.join(tmp, 'update.i8lu')
        package_update(plan, revised, update)

        # A request accepted before the commit keeps serving the base version.
        pinned = service._acquire_view()
        service.update(update)
        assert service.version == versions[1]
        late = service._execute_on(pinned, samples[0])
        assert late.version == versions[0]
        assert late.output.values == expected[versions[0]][0].output.values
        service.close()

        service = DeployService(os.path.join(tmp, 'svc2'))
        package = os.path.join(tmp, 'base2.i8lp')
        package_initial(plan, package)
        service.install(package)
        update = os.path.join(tmp, 'update2.i8lu')
        package_update(plan, revised, update)
        errors = []

        def reader():
            try:
                for number in range(300):
                    sample = samples[number % len(samples)]
                    served = service.predict(sample)
                    assert served.version in versions
                    direct = expected[served.version][number % len(samples)]
                    assert served.output.values == direct.output.values
                    assert {name: tensor.values for name, tensor in served.trace.items()} == \
                        {name: tensor.values for name, tensor in direct.trace.items()}
                    assert dict(served.saturation) == dict(direct.saturation)
            except Exception as exc:  # noqa: BLE001 - collected for the main thread
                errors.append(exc)

        threads = [threading.Thread(target=reader) for _ in range(2)]
        for thread in threads:
            thread.start()
        service.update(update)
        for thread in threads:
            thread.join()
        assert not errors, errors
        assert service.version == versions[1]
        service.close()
        return {'requests_checked': 600, 'versions': list(versions),
                'accepted_version_is_served': True}


def synthetic_residual_spec(width=1024, dense_layers=32, seed=20261208):
    """A residual graph with INT8/INT16 mixed weights and >= 32 MiB payload."""
    import random
    from int8lattice.artifact import NodeMeta, OP_ADD, OP_DENSE, OP_RELU, TensorMeta

    tensors = [TensorMeta('input', 0.05, 1)]
    nodes = []
    previous = 'input'
    checkpoints = {}
    relu_at = {4, 9, 14, 19, 24, 29}
    add_at = {14: 9, 28: 19}
    for layer in range(dense_layers):
        name = f'd{layer}'
        nodes.append(('dense', name, (previous,)))
        previous = name
        if layer in relu_at:
            gate = f'g{layer}'
            nodes.append(('relu', gate, (previous,)))
            previous = gate
        if layer in (9, 19):
            checkpoints[layer] = previous
        if layer in add_at:
            combine = f'a{layer}'
            nodes.append(('add', combine, (previous, checkpoints[add_at[layer]])))
            previous = combine
    for order, (kind, name, sources) in enumerate(nodes):
        tensors.append(TensorMeta(name, 0.01 + (order % 7) * 0.003, (order % 5) - 2))
    index = {tensor.name: position for position, tensor in enumerate(tensors)}
    metas = []
    first_channel = 0
    for kind, name, sources in nodes:
        sources = tuple(index[source] for source in sources)
        if kind == 'dense':
            metas.append(NodeMeta(index[name], OP_DENSE, sources, width, first_channel, width, ()))
            first_channel += width
        elif kind == 'add':
            metas.append(NodeMeta(index[name], OP_ADD, sources, width, 0, 0, (1 << 30, 30, 1 << 30, 30)))
        else:
            metas.append(NodeMeta(index[name], OP_RELU, sources, width, 0, 0, (1 << 30, 30)))

    def channel_stream():
        rng = random.Random(seed)
        for layer in range(dense_layers):
            scale = 0.001 + (layer % 3) * 0.0005
            for channel in range(width):
                number = layer * width + channel
                bits = 16 if number % 8 == 0 else 8
                yield (bits, scale, (number % 13) - 6, 1 << 30, 29, rng.randbytes(width * (bits // 8)))

    return tensors, metas, index[previous], channel_stream


def deploy_footprint():
    import os
    import random
    import resource
    import tempfile
    import threading
    from int8lattice import DeployService
    from int8lattice.artifact import (ChannelData, patched_index, version_of_index, write_package,
                                      write_update_package)

    mib = 1024 * 1024
    tensors, metas, output_tensor, channel_stream = synthetic_residual_spec()
    assert len([meta for meta in metas if meta.op == 0]) <= 40
    assert len(metas) - len([meta for meta in metas if meta.op == 0]) <= 8

    def rss_mib():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    def directory_bytes(directory, update_package):
        total = os.path.getsize(update_package)
        for name in os.listdir(directory):
            try:
                total += os.path.getsize(os.path.join(directory, name))
            except FileNotFoundError:
                pass
        return total

    with tempfile.TemporaryDirectory() as tmp:
        baseline = rss_mib()
        package = os.path.join(tmp, 'big.i8lp')
        summary = write_package(package, input_width=1024, tensors=tensors, nodes=metas,
                                channel_stream=channel_stream, output_tensor=output_tensor)
        assert summary.payload_bytes >= 32 * mib
        assert summary.package_bytes <= int(1.1 * summary.payload_bytes) + 4 * mib
        service = DeployService(os.path.join(tmp, 'svc'))
        service.install(package)
        sample = tuple(0.001 * ((number % 31) - 15) for number in range(1024))
        assert len(service.predict(sample).trace) == len(metas) + 1

        view = service._acquire_view()
        rng = random.Random(99)
        dense = [position for position, meta in enumerate(view.parsed.nodes) if meta.op == 0]
        picks = [(dense[key], (key * 137) % 1024) for key in (0, 5, 11, 17, 23, 28, 30, 31)]
        channels = [ChannelData(node, channel, 16, 0.002, (key % 7) - 3, 1 << 30, 28,
                                rng.randbytes(2048))
                    for key, (node, channel) in enumerate(picks)]
        target = version_of_index(patched_index(view.index, view.parsed, channels))
        update = os.path.join(tmp, 'update.i8lu')
        update_bytes = write_update_package(update, base_version=service.version,
                                            target_version=target, channels=channels)
        assert update_bytes <= 64 * 1024

        peak = {'disk': 0}
        halt = threading.Event()

        def monitor():
            while not halt.is_set():
                peak['disk'] = max(peak['disk'], directory_bytes(os.path.join(tmp, 'svc'), update))
                halt.wait(0.005)

        results, errors = [], []

        def reader():
            try:
                results.append(service.predict(sample))
            except Exception as exc:  # noqa: BLE001 - collected for the main thread
                errors.append(exc)

        watcher = threading.Thread(target=monitor)
        watcher.start()
        threads = [threading.Thread(target=reader) for _ in range(2)]
        for thread in threads:
            thread.start()
        receipt = service.update(update)
        for thread in threads:
            thread.join()
        halt.set()
        watcher.join()
        assert not errors, errors
        assert all(served.version in (receipt.base_version, receipt.version) for served in results)
        assert service.predict(sample).version == target == service.version
        service.close()
        rss_peak = rss_mib()
        assert rss_peak - baseline <= 12, f'peak RSS grew {rss_peak - baseline:.1f} MiB'
        assert peak['disk'] <= summary.package_bytes + 2 * mib
        return {'payload_bytes': summary.payload_bytes, 'package_bytes': summary.package_bytes,
                'update_package_bytes': update_bytes, 'rss_growth_mib': round(rss_peak - baseline, 2),
                'peak_disk_bytes': peak['disk'], 'concurrent_versions': sorted({served.version for served in results})}


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}
WORKFLOWS.update(budget=deployment_budget, lowering=precision_lowering, ranking=cohort_ranking,
                 drift=frozen_drift, search=search_limit)
WORKFLOWS.update(install=deploy_install, update=deploy_update, guard=deploy_guard,
                 recover=deploy_recover, concurrent=deploy_concurrent, footprint=deploy_footprint)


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
