"""多设备分片协同执行的行为测试（仅依赖标准库）。

运行：``python3 -B -m unittest discover -s tests -v``
"""

import random
import threading
import unittest

import int8lattice as il
from int8lattice import distributed as dist
from int8lattice.fixtures import representative_rows, residual_graph
from int8lattice.tensor import quantize


def build_plan():
    graph = residual_graph()
    return graph, representative_rows(), il.compile_graph(graph, il.calibrate(graph, representative_rows()))


def make_cluster(plan, assignment=None, *, devices=None, transport=None):
    if assignment is None:
        partition = dist.auto_partition(plan, 2)
    else:
        partition = dist.build_partition(plan, assignment)
    if devices is None:
        devices = dist.make_devices(partition)
    return dist.DistributedCluster(plan, partition, devices=devices, transport=transport)


class VersionFingerprintTests(unittest.TestCase):
    def test_same_version_compiles_to_same_fingerprint(self):
        graph, rows, plan = build_plan()
        again = il.compile_graph(graph, il.calibrate(graph, tuple(reversed(rows))))
        self.assertEqual(dist.version_fingerprint(plan), dist.version_fingerprint(again))
        self.assertEqual(dist.Version(plan).id, dist.Version(again).id)

    def test_changed_version_has_different_fingerprint(self):
        graph, rows, plan = build_plan()
        mixed = il.compile_graph(graph, il.calibrate(graph, rows), weight_bits={('main', 0): 16})
        other_cal = il.compile_graph(graph, il.calibrate(graph, ((0.0, 0.0), (1.0, 1.0))))
        self.assertNotEqual(dist.version_fingerprint(plan), dist.version_fingerprint(mixed))
        self.assertNotEqual(dist.version_fingerprint(plan), dist.version_fingerprint(other_cal))

    def test_fingerprint_covers_kernel_payload(self):
        graph, rows, plan = build_plan()
        payload = dist.canonical_fingerprint(plan)
        self.assertIsInstance(payload, str) and len(payload) == 64


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.rows, self.plan = build_plan()
        self.assignment = {'main': 'a', 'gate': 'a', 'skip': 'b', 'output': 'b'}

    def test_partition_covers_nodes_and_preserves_kernel_identity(self):
        partition = dist.build_partition(self.plan, self.assignment)
        self.assertEqual(partition.shard_ids, ('a', 'b'))
        self.assertEqual(partition.nodes_of('a'), ('main', 'gate'))
        self.assertEqual(partition.nodes_of('b'), ('skip', 'output'))
        by_name = {i.name: i for i in self.plan.instructions}
        self.assertIs(partition.shard('a').instruction('main').kernel, by_name['main'].kernel)
        self.assertIs(partition.shard('b').instruction('output').kernel, by_name['output'].kernel)
        self.assertEqual(partition.owner('gate'), 'a')

    def test_missing_and_unknown_nodes_rejected(self):
        with self.assertRaises(ValueError):
            dist.build_partition(self.plan, {'main': 'a', 'gate': 'a'})
        with self.assertRaises(ValueError):
            dist.build_partition(self.plan, {
                'main': 'a', 'gate': 'a', 'skip': 'b', 'output': 'b', 'ghost': 'c'})
        with self.assertRaises(ValueError):
            dist.build_partition(self.plan, {'main': '', 'gate': 'a', 'skip': 'b', 'output': 'b'})

    def test_group_form_and_auto_partition(self):
        partition = dist.partition_from_groups(
            self.plan, [('branch-a', ('main', 'gate')), ('branch-b', ('skip', 'output'))])
        self.assertEqual(partition.shard_ids, ('branch-a', 'branch-b'))
        for count in (1, 2, 3, 4):
            auto = dist.auto_partition(self.plan, count)
            self.assertEqual(len(auto.shards), count)
            covered = [name for shard in auto.shards for name in shard.nodes]
            self.assertEqual(tuple(covered), tuple(i.name for i in self.plan.instructions))
        with self.assertRaises(ValueError):
            dist.auto_partition(self.plan, 99)

    def test_device_holds_only_its_shard(self):
        partition = dist.build_partition(self.plan, self.assignment)
        device = dist.Device(partition.shard('a'))
        self.assertEqual(device.nodes, ('main', 'gate'))
        self.assertFalse(hasattr(device, 'plan'))
        self.assertTrue(device.alive)
        # Plan 便捷构造同样只持有切片。
        solo = dist.Device(self.plan, ('skip', 'output'), device_id='b2')
        self.assertEqual(solo.nodes, ('skip', 'output'))
        self.assertEqual(solo.shard.id, 'b2')
        with self.assertRaises(ValueError):
            dist.Device(self.plan, ())


class EquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.rows, self.plan = build_plan()
        rng = random.Random(20261209)
        self.samples = tuple(self.rows)
        self.samples += tuple((rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(20))
        self.samples += ((20.0, -20.0), (120.0, -90.0), (-128.0, 127.0), (0.5, -0.3), (0, 0))
        self.expected = [il.predict(self.plan, sample) for sample in self.samples]

    def assertMatchesSingleDevice(self, cluster, batch_id, ids=None):
        ids = tuple(range(len(self.samples))) if ids is None else ids
        for index, input_id in enumerate(ids):
            got = cluster.result(batch_id, input_id)
            oracle = self.expected[index]
            self.assertEqual(got.output.values, oracle.output.values, msg=f'output at {input_id}')
            self.assertEqual(dict(got.saturation), dict(oracle.saturation),
                             msg=f'saturation at {input_id}')
            self.assertEqual(dict(got.trace), dict(oracle.trace), msg=f'trace at {input_id}')
            self.assertEqual(set(got.saturation), {'input', 'main', 'gate', 'skip', 'output'})
            for count in got.saturation.values():
                self.assertIsInstance(count, int)

    def test_explicit_two_device_partition_matches_every_input(self):
        assignment = {'main': 'a', 'gate': 'a', 'skip': 'b', 'output': 'b'}
        cluster = make_cluster(self.plan, assignment)
        ids = tuple(1000 + i for i in range(len(self.samples)))
        receipt = cluster.submit_batch('b', self.samples, input_ids=ids)
        self.assertEqual(receipt.count, len(self.samples))
        progress = cluster.process_batch('b')
        self.assertFalse(progress.halted, progress.error)
        self.assertEqual(progress.completed, len(self.samples))
        self.assertMatchesSingleDevice(cluster, 'b', ids)

    def test_auto_partitions_and_wire_transport_match(self):
        for count in (1, 2, 3, 4):
            cluster = make_cluster(self.plan, transport=dist.WireTransport())
            # 强制使用指定分片数：重新构造
            partition = dist.auto_partition(self.plan, count)
            cluster = dist.DistributedCluster(
                self.plan, partition, devices=dist.make_devices(partition),
                transport=dist.WireTransport())
            batch_id = f'auto-{count}'
            cluster.submit_batch(batch_id, self.samples)
            progress = cluster.process_batch(batch_id)
            self.assertFalse(progress.halted, msg=f'count={count}: {progress.error}')
            self.assertMatchesSingleDevice(cluster, batch_id)

    def test_one_shot_entry(self):
        assignment = {'main': 'a', 'gate': 'a', 'skip': 'b', 'output': 'b'}
        results = dist.predict_distributed(self.plan, self.samples, assignment=assignment)
        self.assertEqual(len(results), len(self.samples))
        for got, oracle in zip(results, self.expected, strict=True):
            self.assertEqual(got.output.values, oracle.output.values)
            self.assertEqual(dict(got.saturation), dict(oracle.saturation))

    def test_direct_shard_execution_with_cross_device_handoff(self):
        assignment = {'main': 'a', 'gate': 'a', 'skip': 'b', 'output': 'b'}
        partition = dist.build_partition(self.plan, assignment)
        device_a = dist.Device(partition.shard('a'))
        device_b = dist.Device(partition.shard('b'))
        source, input_clipped = quantize((0.5, -0.3), self.plan.input_params)
        # 设备 A 只拿到输入张量，执行自己的 main/gate。
        outputs_a, counts_a = device_a.run({'input': source}, input_id=0)
        self.assertEqual(set(outputs_a), {'main', 'gate'})
        oracle = il.predict(self.plan, (0.5, -0.3))
        self.assertEqual(outputs_a['main'].values, oracle.trace['main'].values)
        self.assertEqual(counts_a['main'], oracle.saturation['main'])
        self.assertEqual(counts_a['gate'], oracle.saturation['gate'])
        # 跨设备交接 gate 张量后，设备 B 执行 skip/output（run 是 execute 别名）。
        outputs_b, counts_b = device_b.run(
            {'input': source, 'gate': outputs_a['gate']}, input_id=0)
        self.assertEqual(set(outputs_b), {'skip', 'output'})
        self.assertEqual(outputs_b['output'].values, (53, 46))
        self.assertEqual(outputs_b['output'].values, oracle.output.values)
        self.assertEqual(counts_b['skip'], oracle.saturation['skip'])
        self.assertEqual(counts_b['output'], oracle.saturation['output'])
        self.assertEqual(input_clipped, oracle.saturation['input'])

    def test_prequantized_tensor_input_matches(self):
        codes, _ = quantize((0.5, -0.3), self.plan.input_params)
        cluster = make_cluster(self.plan)
        cluster.submit_batch('t', [codes, il.Tensor((127, -128), self.plan.input_params)])
        cluster.process_batch('t')
        first = cluster.result('t', 0)
        oracle = il.predict(self.plan, (0.5, -0.3))
        self.assertEqual(first.output.values, oracle.output.values)
        self.assertEqual(first.saturation['input'], 0)
        second = cluster.result('t', 1)
        self.assertEqual(second.saturation['input'], 0)


class BatchContractTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.rows, self.plan = build_plan()
        self.cluster = make_cluster(self.plan)

    def test_default_ids_are_ordinals_and_query_modes(self):
        receipt = self.cluster.submit_batch('b', self.rows[:3])
        self.assertEqual(receipt.input_ids, (0, 1, 2))
        self.cluster.process_batch('b')
        self.assertEqual(self.cluster.result('b', 1).output.values,
                         il.predict(self.plan, self.rows[1]).output.values)
        self.assertEqual(self.cluster.batch('b').result(2).output.values,
                         il.predict(self.plan, self.rows[2]).output.values)

    def test_bare_vector_is_single_input_batch(self):
        receipt = self.cluster.submit_batch('solo', (0.5, -0.3))
        self.assertEqual(receipt.count, 1)
        self.cluster.process_batch('solo')
        self.assertEqual(self.cluster.result('solo', 0).output.values, (53, 46))

    def test_duplicate_and_missing_ids_and_unknown_batch(self):
        with self.assertRaises(ValueError):
            self.cluster.submit_batch('dup', self.rows[:2], input_ids=(7, 7))
        with self.assertRaises(ValueError):
            self.cluster.submit_batch('empty', [])
        with self.assertRaises(ValueError):
            self.cluster.submit_batch('badwidth', [(1.0,)])
        with self.assertRaises(ValueError):
            self.cluster.submit_batch('nan', [(float('nan'), 0.0)])
        with self.assertRaises(dist.BatchNotFound):
            self.cluster.result('nope', 0)
        self.cluster.submit_batch('b', self.rows[:1])
        with self.assertRaises(dist.InputNotFound):
            self.cluster.result('b', 99)
        with self.assertRaises(dist.ResultNotReady):
            self.cluster.result('b', 0)

    def test_bad_batch_does_not_replace_existing(self):
        self.cluster.submit_batch('b', self.rows[:1])
        with self.assertRaises(ValueError):
            self.cluster.submit_batch('b', self.rows[:1])
        self.assertEqual(self.cluster.batch_ids(), ('b',))

    def test_completed_batch_is_not_reexecuted(self):
        self.cluster.submit_batch('b', self.rows[:2], input_ids=('x', 'y'))
        first = self.cluster.process_batch('b')
        self.assertEqual(first.completed, 2)
        second = self.cluster.process_batch('b')
        self.assertEqual(second.attempted, 0)
        self.assertEqual(second.completed, 2)
        found_batch, prediction = self.cluster.query_result('y')
        self.assertEqual(found_batch, 'b')
        self.assertEqual(prediction.output.values,
                         il.predict(self.plan, self.rows[1]).output.values)

    def test_collector_releases_after_ack(self):
        collector = dist.InputCollector(self.cluster)
        payload = [tuple(row) for row in self.rows]
        receipt = collector.submit('c', payload, input_ids=tuple(range(len(payload))))
        self.assertEqual(receipt.status, 'accepted')
        del payload
        self.assertEqual(collector.released_inputs, len(self.rows))
        progress = self.cluster.process_batch('c')
        self.assertFalse(progress.halted)
        self.assertEqual(len(self.cluster.completed_results('c')), len(self.rows))


class FailureRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.rows, self.plan = build_plan()
        self.cases = tuple(self.rows) + ((20.0, -20.0), (120.0, -90.0))
        self.ids = tuple(100 + i for i in range(len(self.cases)))
        self.expected = [il.predict(self.plan, s) for s in self.cases]
        self.assignment = {'main': 'a', 'gate': 'a', 'skip': 'b', 'output': 'b'}
        self.partition = dist.build_partition(self.plan, self.assignment)
        self.device_a = dist.Device(self.partition.shard('a'))
        self.device_b = dist.Device(self.partition.shard('b'))
        self.cluster = dist.DistributedCluster(
            self.plan, self.partition, devices=(self.device_a, self.device_b))
        self.cluster.submit_batch('rec', self.cases, input_ids=self.ids)

    def test_crash_mid_batch_replacement_resumes_and_results_persist(self):
        crash_id = self.ids[3]
        self.device_b.crash_on(input_id=crash_id, node='skip')

        first = self.cluster.process_batch('rec')
        self.assertTrue(first.halted)
        self.assertEqual(first.completed, 3)
        self.assertEqual(first.pending_ids[0], crash_id)

        # 已确认结果仍可按输入编号查询且与单设备一致。
        for i in range(3):
            got = self.cluster.result('rec', self.ids[i])
            self.assertEqual(got.output.values, self.expected[i].output.values)
            self.assertEqual(dict(got.saturation), dict(self.expected[i].saturation))
        with self.assertRaises(dist.ResultNotReady):
            self.cluster.result('rec', crash_id)

        # 设备退出后未替换前，驱动仍然安全停在同一分片。
        down = self.cluster.process_batch('rec')
        self.assertTrue(down.halted)
        self.assertEqual(down.completed, 3)
        self.assertFalse(self.device_b.alive)
        with self.assertRaises(dist.DeviceLost):
            self.device_b.execute_node('output', (), input_id=crash_id)

        # 同版替换设备接入。
        replacement = dist.Device(self.partition.shard('b'), device_id='b-new')
        old = self.cluster.replace_device(replacement, old=self.device_b)
        self.assertIs(old, self.device_b)
        self.assertEqual(self.cluster.device('b'), replacement)

        second = self.cluster.process_batch('rec')
        self.assertFalse(second.halted, second.error)
        self.assertEqual(second.completed, len(self.cases))

        for i, input_id in enumerate(self.ids):
            got = self.cluster.result('rec', input_id)
            self.assertEqual(got.output.values, self.expected[i].output.values)
            self.assertEqual(dict(got.saturation), dict(self.expected[i].saturation))
        # 崩溃输入由替换设备从头重新交付了整条 b 分片。
        self.assertIn((crash_id, 'skip'), replacement.call_log)
        self.assertIn((crash_id, 'output'), replacement.call_log)
        # 替换后整批结果可按顺序取出。
        all_results = self.cluster.predictions('rec')
        self.assertEqual([r.output.values for r in all_results],
                         [e.output.values for e in self.expected])

    def test_explicit_exit_then_new_device_registration(self):
        self.cluster.process_batch('rec', max_entries=2)
        self.assertEqual(self.cluster.status('rec')['completed'], 2)
        self.device_a.exit('power loss')
        self.assertFalse(self.device_a.alive)
        progress = self.cluster.process_batch('rec')
        self.assertTrue(progress.halted)
        replacement_a = dist.Device(self.partition.shard('a'), device_id='a-replacement')
        self.cluster.register(replacement_a)
        progress = self.cluster.process_batch('rec')
        self.assertFalse(progress.halted, progress.error)
        self.assertEqual(progress.completed, len(self.cases))

    def test_wrong_version_device_rejected(self):
        other = il.compile_graph(self.graph, il.calibrate(self.graph, ((0.0, 0.0), (1.0, 1.0))))
        wrong = dist.Device(dist.build_partition(other, self.assignment).shard('b'))
        with self.assertRaises(dist.VersionMismatch):
            self.cluster.register(wrong)
        # 原有设备绑定不受影响。
        self.assertIs(self.cluster.device('b'), self.device_b)

    def test_unknown_shard_registration_rejected(self):
        fake_shard = dist.Shard('ghost', self.cluster.version.id,
                                self.cluster.version.fingerprint,
                                (self.partition.shard('a').instructions[0],))
        with self.assertRaises(ValueError):
            self.cluster.register(dist.Device(fake_shard))


class AliasImportTests(unittest.TestCase):
    def test_alias_modules_expose_same_api(self):
        from int8lattice import cluster as cluster_mod
        from int8lattice import device as device_mod
        from int8lattice import sharding as sharding_mod
        from int8lattice import batch as batch_mod
        from int8lattice import serving as serving_mod
        self.assertIs(cluster_mod.Cluster, dist.DistributedCluster)
        self.assertIs(device_mod.Device, dist.Device)
        self.assertIs(sharding_mod.build_partition, dist.build_partition)
        self.assertIs(batch_mod.InputCollector, dist.InputCollector)
        self.assertIs(serving_mod.predict_distributed, dist.predict_distributed)
        # 包根公开入口可用。
        self.assertTrue(callable(il.predict_distributed))
        self.assertTrue(callable(il.build_partition))
        self.assertIs(il.Cluster, dist.DistributedCluster)


class ThreadingTests(unittest.TestCase):
    def test_concurrent_batches_are_serialized_and_correct(self):
        _, _, plan = build_plan()
        partition = dist.auto_partition(plan, 4)
        cluster = dist.DistributedCluster(plan, partition, devices=dist.make_devices(partition))
        rng = random.Random(7)
        batches = []
        for b in range(2):
            samples = tuple((rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(12))
            batches.append((f'thread-b-{b}', samples,
                            [f'b{b}-{i}' for i in range(len(samples))],
                            [il.predict(plan, s) for s in samples]))

        def worker(batch_id, samples, ids, expected):
            cluster.submit_batch(batch_id, samples, input_ids=ids)
            progress = cluster.process_batch(batch_id)
            self.assertFalse(progress.halted, progress.error)
            for input_id, oracle in zip(ids, expected, strict=True):
                got = cluster.result(batch_id, input_id)
                self.assertEqual(got.output.values, oracle.output.values)
                self.assertEqual(dict(got.saturation), dict(oracle.saturation))

        threads = [threading.Thread(target=worker, args=batch) for batch in batches]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())


if __name__ == '__main__':
    unittest.main(verbosity=2)
