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
| `finetune` | 逐步公布半平方误差并产出可预测的整数制品 | 空训练集、非法学习率或步数拒绝 |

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

### 有监督微调

```python
from int8lattice import calibrate, compile_graph, finetune, predict
from int8lattice.fixtures import representative_rows, residual_graph

graph = residual_graph()
plan = compile_graph(graph, calibrate(graph, representative_rows()))
dataset = [((0.5, -0.3), (0.4, 0.33)), ((1.5, 1.0), (0.75, 0.9))]
result = finetune(plan, dataset, learning_rate=0.05, steps=12)
print([step.loss for step in result.steps])
print(predict(result.plan, (0.5, -0.3)).output.values)
```

`finetune` 在全 INT8 的 Dense、Add、ReLU 图上微调实值权重，激活量化参数、逐输出通道权重尺度和偏置保持计划中的冻结值。每步公布设备整数输出反量化后的样本平均半平方误差，再按整批平均直通梯度更新实值权重；每步记录更新后的实值权重与量化码，量化码不变的区间实值权重仍逐步移动。灵敏度以实际反量化量纲为准：残差两路等权，共享中间值在各消费支路的贡献合计，ReLU 对非正输入无贡献；实际被截断的值灵敏度为零，恰好落在端点的值保持完整灵敏度，单纯舍入不改变灵敏度。`result.plan` 是与末次更新对应的最终整数制品，可直接走 `predict` 入口。
