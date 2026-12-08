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
| `package_initial` / `DeployService.install` | 初装包装入服务目录并按整版推理 | 损坏或超 64 位偏置的制品拒绝 |
| `package_update` / `DeployService.update` | 增量包换版后与新编译结果完全一致 | 基版不符或制品损坏时保留当前服务 |
| `DeployService` | 中断的安装重启后恢复完整版本 | 已回执成功的更新跨重启生效 |
| `DeployService.predict` | 更新期间接单以接单时整版返回 | 在途请求版本不被换版污染 |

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

### 初装与增量部署

```python
from int8lattice import (ChannelPatch, DeployService, calibrate, compile_graph,
                         package_initial, package_update, replace_channels)
from int8lattice.fixtures import representative_rows, residual_graph

graph = residual_graph()
calibration = calibrate(graph, representative_rows())
plan = compile_graph(graph, calibration)

package_initial(plan, 'base.i8lp')            # 初装包：自包含、可校验、确定性版本
service = DeployService('/tmp/int8lattice')   # 设备侧服务目录
service.install('base.i8lp')                  # 包被移入服务目录

# 通道 ('main', 0) 换位宽到 INT16，通道 ('skip', 1) 换码与偏置：两支残差同时变更
donor = compile_graph(graph, calibration, weight_bits={('main', 0): 16})
kernel = donor.instructions[0].kernel
wide = ChannelPatch(kernel.channels[0].values, 16, kernel.channels[0].scale,
                    kernel.bias[0], kernel.scales[0])
skip = plan.instructions[2].kernel
other = ChannelPatch(skip.channels[1].values, 8, skip.channels[1].scale,
                     skip.bias[1] + 5, skip.scales[1])
revised = replace_channels(plan, {('main', 0): wide, ('skip', 1): other})

package_update(plan, revised, 'fix.i8lu')     # 增量包：至多 8 个通道
service.update('fix.i8lu')                    # 回执即已持久提交，跨重启生效
served = service.predict((0.5, -0.3))         # 返回版本、逐节点整数码、量化参数和饱和计数
print(served.version, served.output.values, dict(served.saturation))
```

拓扑、形状和激活量化参数保持一致时，可更新全连接输出通道的权重码、位宽、尺度、偏置及整数缩放结果；设备偏置限制为有符号 64 位。更新期间继续接单和推理，请求以接单时生效的整版返回，与该编译版本完全一致。基版不符或制品损坏时保留当前服务；安装中断后重启恢复完整版本。权重载荷至少 32 MiB 的残差图上，初装包至多为载荷的 1.1 倍加 4 MiB，至多 8 通道的更新包至多 64 KiB；两个请求和一次更新并行时，制品、更新包和临时文件总占用峰值至多为初装包加 2 MiB，进程峰值常驻内存至多为未加载基线加 12 MiB。服务只驻留索引，权重码按通道流式读取。
