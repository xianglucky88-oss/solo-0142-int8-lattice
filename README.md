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

## 仅签名 32 位整数目标的窄整数部署

宿主机路径用 Python 无界整数累加（`int8lattice.accumulators`），不能证明混合 INT8/INT16 全连接能在只有有符号 32 位乘加通道的设备上执行。`int8lattice.device` 与 `int8lattice.i32` 按设备字宽建模，提供两类可部署通道与按输出通道的直接乘加资格查询：

- `i32` 是设备字模型：每个操作数和结果都经 `word()` 断言落在 `[-2^31, 2^31-1]`，乘法仅在精确乘积也入字时合法，无任何 64 位运算。
- `mac_eligibility(channel, inputs, zero_point)` 逐输出通道返回静态最坏边界、本批实际边界以及 `static_eligible` / `observed_eligible`。INT8×INT8 与 INT8×INT16 的单次乘积都在字内，只有累加可能越界。
- `deploy_dense(plan, tensor)` 对静态合格通道发 `direct-32` 单字乘加通道；对越界通道发 `wide-2x32` 通道——用两个 32 位字合成的 `WideAccumulator` 精确累加，1024 维以上宽层、抵消项和偏置都不回绕。两条通道输出逐位一致。
- 重标度只用 15 位 chunk 的 32 位乘加与移位完成（`device_requant`），并列舍入远离零；当结果超出设备字宽时保留精确值，仅在原 INT8 输出边界饱和。`audited_deploy_dense` 同时返回逐类设备操作计数与零字宽违规证据。
- `int8lattice.exact_reference.reference_dense` 是独立的无限精度整数参考；`fractional_reference_dense` 从原始浮点与有理尺度出发复核。`permute_dimensions` 与 `deploy_batch` 验证维度同构重排、样本顺序与批次变化不改变对应结果。

```python
from int8lattice import Quantization, deploy_dense, mac_eligibility, reference_dense
from int8lattice.tensor import Tensor

eligibility = mac_eligibility(weight_channel, activation_codes, zero_point)
deployment = deploy_dense(dense_plan, activation)          # 自动选 direct / wide
assert [c.accumulator for c in deployment.channels] == list(reference_dense(dense_plan, activation)['dots'])
print(deployment.report(0).lane, deployment.saturation_count)
```

工作流 `mac` 给出逐通道资格边界，`wide` 在 2048 维混合精度层上对照精确参考、演示朴素单字通道的回绕与宽通道的精确结果，并检查重排与批次不变性及设备操作审计。随机差分与字宽单元测试位于 `tests/`：

```bash
python3 -B -m scripts.verify mac
python3 -B -m scripts.verify wide
python3 -B -m scripts.device_stress
python3 -m unittest discover -s tests
```
