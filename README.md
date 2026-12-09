# INT8 Lattice

INT8 算子图与逐通道量化。供量化工程师检查一个小型 Dense 残差网络从浮点校准到 INT8 执行的尺度、边界和误差。

## 构建与样例

使用 Linux 和 Python 3.11.2。库只依赖 Python 标准库，从仓库根目录可直接导入 `int8lattice`。

```bash
python3 --version
python3 -m compileall -q int8lattice scripts
python3 -B -m scripts.verify
```

容器构建会确认 Python 补丁版本并编译字节码。容器默认执行五个可重放的工作流并输出 JSON。

```bash
docker build -t int8-lattice .
docker run --rm --network none int8-lattice
```

## 嵌入 Python 程序

```python
from int8lattice import calibrate, compare, compile_graph, predict
from int8lattice.fixtures import representative_rows, residual_graph

graph = residual_graph()
plan = compile_graph(graph, calibrate(graph, representative_rows()))
prediction = predict(plan, (0.5, -0.3))
print(prediction.output.values, prediction.output.real())
print(compare(plan, [(-0.4, 0.6), (0.8, -0.3)])['output'])
```

## 工作流

| 入口 | 结果 | 边界 |
| --- | --- | --- |
| `calibrate` | 校准记录包含零的范围并可重现量化参数 | 非有限样本拒绝进入范围统计 |
| `compile_graph` | 按有向图检查形状并打包权重及偏置 | 错维或缺少范围的分支在运行前拒绝 |
| `predict` | Dense、Add 和 ReLU 在整数域按尺度串联 | 不兼容的输入张量在进入算子前拒绝 |
| `compare` | 量化输出可与同一网络浮点输出逐节点比较 | 空评估集明确拒绝 |
| `predict` | 饱和计数随推理结果返回 | 并列正负舍入和超范围值使用明示规则 |

`python3 -B -m scripts.verify <workflow>` 可独立运行一个工作流。完整接口、数据契约和验证边界见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。独立测试套件暂缓，仓库提供生产接口的有界工作流检查。

### 逐通道混合精度与部署预算

```python
from int8lattice import Cohort, calibrate, select_precision
from int8lattice.fixtures import representative_rows, residual_graph

graph = residual_graph()
calibration = calibrate(graph, representative_rows())
cohorts = [Cohort("shift", ((-1.3, -1.9),), max_error=0.0066)]
selection = select_precision(graph, calibration, cohorts, byte_budget=10)
print(selection.selected.layout, selection.selected.passed)
print(len(selection.weight_payload()), selection.audit(cohorts))
```

预算统计可达 Dense 指令的 INT8 和 INT16 权重码字节，激活仍使用 INT8，缩放和偏置单独核算。手动编译时 `weight_bits={("main", 0): 16}` 指定节点和输出通道。按分组误差及输出饱和率排序，`selected.passed` 表示各组是否同时达标。`audit` 在固定计划上复核新数据，不重新搜索布局。

### 同一版本多设备分片执行与故障替换

单台设备放不下完整残差图时，把**同一份编译结果**（内容指纹即版本号）按节点切成互不相交的分片，每台 `Device` 运行时只持有自己承担的 `Instruction`（含打包权重、偏置与乘子）。控制面 `DistributedCluster` 负责批次确认、拓扑交付与结果库；每个节点仍由原内核执行，因此每条输入的整数输出和各节点饱和计数与单设备 `predict` 逐值一致。

```python
from int8lattice import calibrate, compile_graph
from int8lattice.distributed import (
    Device, DistributedCluster, InputCollector, build_partition,
)
from int8lattice.fixtures import representative_rows, residual_graph

plan = compile_graph(residual_graph(), calibrate(residual_graph(), representative_rows()))
# 残差主支（main/gate）与旁路+合并（skip/output）分到两台设备
partition = build_partition(plan, {
    'main': 'device-a', 'gate': 'device-a',
    'skip': 'device-b', 'output': 'device-b',
})
device_a = Device(partition.shard('device-a'))
device_b = Device(partition.shard('device-b'))
cluster = DistributedCluster(plan, partition, devices=(device_a, device_b))

# 采集端提交一批输入并拿到确认回执；此后采集端即可释放自己的原始批次
rows = representative_rows()
receipt = InputCollector(cluster).submit('batch-1', rows, input_ids=range(100, 100 + len(rows)))

# 处理中 device-b 在输入 103 的 skip 节点上退出
device_b.crash_on(input_id=103, node='skip')
progress = cluster.process_batch('batch-1')      # 已完成的输入仍可按编号查询
cluster.result('batch-1', 100)                    # -> Prediction（output.values / saturation）

# 同版替换设备（同一内容指纹、同一分片编号）接入，原批续跑未完成输入
replacement = Device(partition.shard('device-b'), device_id='device-b-replacement')
cluster.replace_device(replacement, old=device_b)
cluster.process_batch('batch-1')                  # 整批完成
cluster.result('batch-1', 103).output.values      # 与 predict(plan, 原输入) 完全一致
```

要点与边界：

- `submit_batch` 在确认前完成全部输入的量化与契约校验（非有限、宽度不符、INT8 参数量不一致均拒绝且不建批）；回执后控制面保留归一化整数码，采集端可释放原始输入。
- 结果按 `(批次号, 输入编号)` 查询：`cluster.result(batch_id, input_id)`，整数编号也可按提交序号解释；未完成/随设备退出丢失的输入抛 `ResultNotReady`。
- 设备退出时当前输入的尝试整体作废并回到待交付，批次驱动安全停止；登记同指纹替换设备后再次 `process_batch` 即从第一条未完成输入继续，已确认结果不重复执行、始终可查。不同版本的设备接入抛 `VersionMismatch`。
- 分区可用 `build_partition(plan, {节点: 分片})`、`partition_from_groups` 或 `auto_partition(plan, device_count)`；`predict_distributed(...)` 提供无故障的一键入口。`WireTransport` + `encode_tensor/decode_tensor` 可模拟跨设备无损传输边界。
- 验证：`python3 -B -m scripts.verify distributed`（含故障切换全流程与 11 条输入的逐值对拍），`python3 -B -m unittest discover -s tests`。

