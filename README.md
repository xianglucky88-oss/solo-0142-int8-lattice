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

### 多全连接专家与整窗容量分配

残差图的单条 `main` 分支可扩展为多个全连接专家。调用方在整个推理窗口上提供 `N × E` 的门控整数码矩阵和每个专家的窗口容量；分配器为每条输入选择两个不同专家的有序编号对，在每专家席位不超配的约束下最大化入选席位门控码之和，并列时取输入顺序上有序对序列字典序最小者。分配在整窗上一次性求解，`batch_size` 只切分独立的逐行执行循环，不改变分配或输出。

```python
from int8lattice import (calibrate_experts, compile_experts,
                          predict_expert_window)
from int8lattice.fixtures import (expert_bank, expert_gate_codes,
                                   expert_calibration_capacities,
                                   expert_window_rows, expert_window_capacities,
                                   representative_rows)

bank = expert_bank()                       # 3 个 FC 专家 + 共享 skip
cal_rows = representative_rows()
cal_gates = expert_gate_codes(cal_rows)    # N_cal x 3 门控整数码
calibration = calibrate_experts(
    bank, cal_rows, cal_gates, expert_calibration_capacities())
artifact = compile_experts(bank, calibration)   # 各专家独立激活/权重量化参数

rows = expert_window_rows()
gates = expert_gate_codes(rows)            # 生产中由门控量化产出
result = predict_expert_window(
    artifact, rows, gates, expert_window_capacities(), batch_size=2)
print(result.assignment.pairs)              # 每行的有序专家编号对
print(result.codes)                         # 融合后的 INT8 整数码矩阵
print(result.expert_computations)           # 可行时恒为 2 * N
```

输出码按规格融合得到：先执行两个被选专家的整数 Dense 并解码为实值，取均值后加上共享跳连分支的实值，再用输出量化参数走现有 `quantize` 的并列远离零舍入与 `[-128, 127]` 饱和（仅一次融合舍入）。校准用同一分配规则把校准行分给专家，各专家激活范围只来自其所分行的浮点参考值；任一专家没有分到校准行时 `calibrate_experts`/`publish_experts` 拒绝发布制品。窗口无合法分配时抛出 `ExpertAllocationError` 拒绝整窗，错误与 `ExpertMeter` 中的专家计算计量均为零。`python3 -B -m scripts.verify experts` 运行有界工作流检查，`python3 -B -m unittest discover -s tests` 运行完整规格测试。
