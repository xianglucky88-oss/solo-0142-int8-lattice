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

### 可续查部署选择、评估额度与最优证明

当预算内布局数超过旧的候选上限时，一次性枚举会抛错且拿不到候选或续查状态。`int8lattice.deployment` 在同一套整数执行与 cohort 门槛之上提供额度受限、可暂停恢复的部署搜索：

```python
from int8lattice import select_deployment, DeploymentSearch, resume_deployment
from int8lattice.deployment_fixtures import scaled_deployment_scenario

graph, calibration, cohorts, budget, quota = scaled_deployment_scenario()
result = select_deployment(graph, calibration, cohorts,
                           byte_budget=budget, evaluation_quota=quota)
print(result.status)            # proven_optimal / proven_no_solution / undecided
print(result.selected.layout)  # (payload_bytes, promoted channel ids)
print(result.evaluations_used, len(result.weight_payload()))
print(result.evidence_check()["consistent"])

session = DeploymentSearch(graph, calibration, cohorts, byte_budget=budget)
part = session.run(4)           # 额度用尽后 status=undecided
state = part.state              # JSON 可序列化检查点（含逐节点样本证据）
again = resume_deployment(state, graph, calibration, cohorts, evaluation_quota=16)
```

- **排序与候选**：达标布局按实际导出权重载荷字节升序；字节并列按升档通道标识 `(节点名, 输出通道)` 字典序稳定排序。候选必须是同一个完整整数布局，且同时满足全部分组的最大误差与饱和率门槛。
- **三态结论**：按规范顺序评估前缀，首个全群达标布局即 `proven_optimal`——所有更优排名布局均已完整评估并否决，无需枚举后缀；全部预算内布局评估完仍无达标为 `proven_no_solution`；额度耗尽且证明未完成时为 `undecided`，已评估候选与证据仍可交付。
- **暂停与恢复**：检查点可 JSON 序列化；恢复时已完整评估的布局走缓存，不重复编译/测量、不消耗额度；`run(0)` 是跨零额度的空续跑。检查点指纹绑定图结构、校准量化参数、分组样本、字节预算与可升档通道集合，任一改变（图、量化参数或样本变化）恢复时抛 `ValueError`。
- **可复核证据**：每次完整评估保留逐 cohort、逐样本、逐节点的参考值/整数实数值/码、逐元素误差、最大平均误差与饱和计数；`check_layout_evidence` 可由节点与样本记录重算分组结果。`result.weight_payload()` 即实际导出权重字节，长度等于布局载荷且不超过预算。
- **规模场景**：`deployment_fixtures.scaled_deployment_scenario()` 给出两条独立输出贡献、在 Add 处跨支路抵消的部署图：12 个可升档通道、预算内 299 种布局；在 16 次完整评估额度内以 12 次评估交付 `proven_optimal`（最优为单通道 `("branch_b", 4)`，26 字节）。

验证与行为测试：

```bash
python3 -B -m scripts.verify deployment   # 结构化 JSON 证据
python3 -B tests/test_deployment_resume.py  # 17 项契约测试（无需 pytest）
```

`select_precision(..., evaluation_quota=16)`、`select_precision(..., upgrade_channels=...)` 或 `select_precision(..., state=...)` 也会进入同一可续查引擎，返回对象同时保留 `.plan/.selected/.alternatives/.audit()/.weight_payload()` 旧接口与 `.status/.state/.candidates/.evaluations_used/.resume()` 新接口；不带新参数时原全量排序与候选上限报错行为不变。
