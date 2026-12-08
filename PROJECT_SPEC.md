# INT8 Lattice 项目规格

## 使用者与输入

供量化工程师检查一个小型 Dense 残差网络从浮点校准到 INT8 执行的尺度、边界和误差。

## 核心实体

- 运算图节点
- 校准范围
- 激活量化参数
- 逐通道权重
- 定点指令计划
- 节点张量与饱和计数
- 配对误差报告

## 行为与边界

- 输入图按拓扑次序提供，节点名唯一且不得使用保留的 input 名称。编译只发出到达指定输出的节点，所有源节点必须存在且形状符合算子约束。
- 激活使用有符号非对称 INT8，范围包含零。每个 Dense 输出通道使用对称权重尺度，权重码在 [-127, 127]。偏置按输入尺度和通道尺度的乘积编码。
- 点积以 Python 整数累加，使用定点乘子和移位重标度。并列舍入远离零。Add 在同一整数域合成分支后只舍入一次。最终张量码饱和到 [-128, 127]。
- 可传浮点向量，或传带同一尺度和零点的 INT8 张量。饱和数表示该转换落在带符号范围之外的元素数。ReLU 对负激活的截断是算子语义。
- 浮点参考路径求同一图的节点输出。误差报告包含逐节点元素计数、最大和平均绝对误差及饱和数。该库面向标量 CPU 参考执行，使用 Python 整数避免固定字长累加回绕。

## 职责

- `tensor` 负责张量契约、量化参数及有限浮点输入。
- `calibration` 负责收集范围、量化每个权重通道及偏置打包。
- `arithmetic` 负责整数边界、舍入、饱和及累加。
- `graph` 负责图节点、依赖、尺寸和指令编译。
- `operators` 负责整数 Dense、Add 和 ReLU 分派。
- `runtime` 负责公开入口与推理轨迹。
- `reference` 负责浮点路径、比较与误差统计。

## 工作流与验证

| ID | 接口 | 成功结果 | 拒绝或边界 |
| --- | --- | --- | --- |
| `calibrate` | `calibrate` | 校准记录包含零的范围并可重现量化参数 | 非有限样本拒绝进入范围统计 |
| `compile` | `compile_graph` | 按有向图检查形状并打包权重及偏置 | 错维或缺少范围的分支在运行前拒绝 |
| `execute` | `predict` | Dense、Add 和 ReLU 在整数域按尺度串联 | 不兼容的输入张量在进入算子前拒绝 |
| `compare` | `compare` | 量化输出可与同一网络浮点输出逐节点比较 | 空评估集明确拒绝 |
| `saturate` | `predict` | 饱和计数随推理结果返回 | 并列正负舍入和超范围值使用明示规则 |

每个工作流由 `.project-runtime.json` 中的命令以实际公开接口执行，并输出结构化观察值。`compileall` 检查字节码构建。独立测试套件暂缓。

## 逐通道混合精度、实际字节预算与 cohort 门槛

- `select_precision` 执行以码字节限制精度分配。打包载荷满足预算。边界为低于全 INT8 大小时拒绝。
- `compile_graph` 执行混合精度实际整数降级。在同一输入上获得更低最大误差。边界为未知节点或非法通道拒绝。
- `select_precision` 执行按数据群做精度排序。在预算内优先选全群通过的布局。边界为单群退化会改变排序。
- `SelectedPrecision.audit` 执行部署计划固定后复核。输出阶跃变化而版型和权重载荷保持一致。边界为漂移可使原布局越过门槛。
- `select_precision` 执行搜索规模与数据群去重。超限返回清晰错误，无部分选择。边界为重名数据群拒绝。

## 可续查部署选择、评估额度与最优证明

- 入口 `select_deployment(graph, calibration, cohorts, *, byte_budget, upgrade_channels=None, evaluation_quota=None, max_layouts=None, state=None)`；会话句柄 `DeploymentSearch` 提供 `run(quota=None)`、`step()`、`checkpoint()/pause()`、`restore(state, ...)`，模块级 `resume_deployment(state, ...)` 恢复检查点。`select_precision` 传入 `evaluation_quota/upgrade_channels/state` 时委托同一引擎；不带新参数时原全量排序与候选上限报错行为不变。
- 可升档通道显式为 `(节点名, 输出通道号)` 元组集合，缺省为所有可达 Dense 输出通道。基线为全部权重按 INT8 码的实际字节；基线超过 `byte_budget` 拒绝。升档通道每通道增加 `len(该行权重)` 字节（INT8 一码一字节，INT16 一码两字节）。
- 布局宇宙按 `(实际载荷字节升序, 升档通道标识元组字典序)` 稳定排序；搜索按该规范顺序评估前缀。一次完整评估指在同一完整整数布局上编译并测量全部分组的全部样本。
- 结论三态：首个全部分组（最大误差与饱和率门槛）通过的规范序布局为 `proven_optimal`，其前所有布局均已完整评估并否决；全部预算内布局评估完仍无达标为 `proven_no_solution`；额度耗尽而前缀未证完为 `undecided`。结果暴露 `.status/.selected/.candidates/.evaluations/.evaluations_used/.state/.plan/.weight_payload()/.audit()/.resume()`，并兼容旧 `SelectedPrecision` 的 `.alternatives`。
- 检查点为 JSON 可序列化字典，含版本、SHA-256 身份指纹、预算、升档通道、完整布局顺序、已完成布局的分组聚合与逐节点样本证据及选中项。恢复时重算指纹并比对图（节点/算子/权重/偏置）、校准量化参数与范围、分组名/门槛/样本、预算与升档集合；不一致抛 `ValueError`。已完整评估布局按布局标识缓存，续跑只对未评估布局计数，`run(0)` 不产生新评估。
- 证据包含每个 cohort、样本、节点的参考浮点向量、整数量化实数值、码、逐元素绝对误差、最大/平均误差与饱和计数；`check_layout_evidence` 可由节点与样本记录重算分组结果。导出载荷由 `encode_weights(plan)` 生成，长度等于布局载荷且不超过预算。
- 规模验收夹具 `int8lattice/deployment_fixtures.py`：双 Dense 支路（各 6 个输出通道、输入宽 2）经 ReLU 与 Add 形成独立坐标贡献和跨支路抵消；预算 30 字节内 299 种布局、12 个可升档通道；`evaluation_quota=16` 时在 12 次完整评估内交付 `proven_optimal`（最优为单通道 `("branch_b", 4)`，26 字节）。`python3 -B -m scripts.verify deployment` 与 `python3 -B tests/test_deployment_resume.py` 断言该行为及暂停恢复、身份拒绝、三态与证据核对。
