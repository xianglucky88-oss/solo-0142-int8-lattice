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

## 可选逐特征激活量化

当各特征量级悬殊时，逐张量共用一组激活尺度会让弱信号失去分辨率。`calibrate` 的 `feature_nodes` 可为残差链（两路 Dense、Add、ReLU 及后继全连接）中的任意节点（含 `input`）选择逐特征 INT8 参数：每个特征独立校准、范围含零，恒零特征退化为 `scale=1, zero=0` 仍可推理。

```python
from int8lattice import calibrate, compile_graph, integer_manifest, predict, reference_predict
from int8lattice.fixtures import weak_signal_graph, weak_signal_rows

graph = weak_signal_graph()
rows = weak_signal_rows()
nodes = ['input', *(name for name, _ in graph.nodes)]
calibration = calibrate(graph, rows, feature_nodes=nodes)
plan = compile_graph(graph, calibration, weight_bits={('main', 1): 16})
prediction = predict(plan, rows[0])
print(integer_manifest(plan)['nodes'][0]['kernel']['mode'])      # per_feature
print(prediction.trace['output'].values, prediction.saturation)  # 逐节点整数码与饱和计数
assert reference_predict(plan, rows[0])['output'].values == prediction.output.values
```

逐特征 Dense 把偏置打包到每输出通道的锚点输入特征整数域，运行时将锚点项、各输入重标度项与偏置归一化到同一定点尺度精确求和，再以一次并列远离零舍入得到输出码（整个算子单次舍入）；Add 与 ReLU 同样只在整数域做一次舍入。已发布载荷只含整数码、Q0.31 乘子和移位，可在仅支持整数运算的设备上执行。`reference_predict` 是独立实现的精确整数参考，逐节点码与运行时一致；按编号对齐的结果不受输入顺序或切批影响（`predict_many`）。强特征干扰且输出未饱和时，弱信号通道的最大绝对误差显著小于逐张量模式；不指定 `feature_nodes` 时结果与原逐张量模式逐码相同。
