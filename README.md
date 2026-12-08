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

### 无样本有界编译

设备在没有样本时即可取得可复用的有界计划，或在编译期间被明确拒绝；激活按整数码以每码一字节核算，权重、尺度和单元素标量免计。

```python
from int8lattice import BudgetExceeded, compile_bounded, run_bounded
from int8lattice.fixtures import representative_rows, residual_graph

graph = residual_graph()
calibration = calibrate(graph, representative_rows())
try:
    plan = compile_bounded(graph, calibration, activation_byte_budget=6, operator_budget=4)
except BudgetExceeded:
    raise  # 没有满足两项上限的执行方式：编译期明确拒绝
print(plan.workspace_peak_bytes, plan.execution_count, plan.operator_executions)
print(plan.audit())  # 仅重放公开工作区事件即可独立核对
prediction = run_bounded(plan, (0.5, -0.3))
print(prediction.output.values, prediction.observed_peak_bytes, prediction.execution_count)
```

`compile_bounded` 对至多十二个可达算子做精确的状态空间搜索，必要时以重算（同一算子多次执行、分别计费）换取更低的激活峰值；找不到同时落在两个预算内的执行方式时抛出 `BudgetExceeded`。`run_bounded` 的整数输出码和量化参数与原 `predict` 推理完全一致。`python3 -B -m scripts.verify bounded` 可独立重放该工作流。
