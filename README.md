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
| `stream` | 切分粒度不影响样本编号、输出位置、逐节点整数码及截断计数 | 不兼容的分片张量或非法卷积配置在进入算子前拒绝 |

`python3 -B -m scripts.verify <workflow>` 可独立运行一个工作流。完整接口、数据契约和验证边界见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。独立测试套件暂缓，仓库提供生产接口的有界工作流检查。

### 多通道整数流式因果卷积

```python
from int8lattice import Conv1D, compile_conv, open_stream, run_sequence
from int8lattice.qparams import Quantization

spec = Conv1D((((0.6, -0.4), (0.1, 0.2), (-0.3, 0.5)),
               ((0.04, 0.1), (-0.2, 0.3), (0.25, -0.15))),
              (0.03, -0.02), dilation=2, stride=3)
plan = compile_conv(spec, Quantization(0.015, -24), Quantization(0.014, -74), Quantization(0.021, -44))
stream = open_stream(plan)
delivery = stream.push([(0.5, -0.3), (0.1, 0.2), (-0.4, 0.6), (0.2, 0.1)])
for record in delivery.outputs:
    print(record.position, record.sample, record.output.values, record.nodes['conv'].samples)
```

`Conv1D` 按输出通道 × 卷积核拍 × 输入通道给出浮点权重，支持非单位膨胀与步幅。左侧边界为实值零，以输入张量零点码参与整数累加；无卷积残差与卷积路同下采样率，两路在同一绝对采样位置合流，各自在算子输出边界单次舍入并饱和。`open_stream` 的每个实例独立推进交错序列；`push` 交付片段到达后已确定的输出，片段之间的常驻内存不超过感受野 × 通道数。任意切分粒度下，可按算子和位置查询的样本编号、输出位置、逐节点整数码及实际截断计数都与 `run_sequence` 完整序列参考一致。样本可传浮点向量或带同一尺度和零点的 INT8 `Tensor`。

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
