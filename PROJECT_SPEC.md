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

## 多全连接专家与整窗容量分配

- `ExpertBank` 定义至少两个同输入/输出宽度的全连接专家与一个共享跳连 Dense；专家可为 `Dense` 或 `Expert` 规格，形状在构造时校验。
- `assign_experts(gate_codes, capacities)` 在整个窗口上求解分配：每条输入选择两个不同专家，规范表示为按编号升序的有序对 `(a, b)`；专家 `e` 的席位计数不得超过 `capacities[e]`（容量可传单个整数或每专家序列，非负整数）。合法分配最大化入选席位门控整数码之和；并列时取按输入原顺序排列的有序对序列字典序最小者。动态规划按输入顺序保留每个用量向量下 `(得分降序, 对序列升序)` 的最优前缀，结果与穷举枚举一致。
- 无合法分配时抛 `ExpertAllocationError` 拒绝整窗（不产生部分结果），异常与传入 `ExpertMeter` 的专家计算计量均为零；可行时每条输入恰好消耗两次专家计算，`ExpertWindowPrediction.expert_computations == 2 * N`。
- `calibrate_experts` 对校准行使用同一分配规则；每个专家的激活范围只由分给该专家的校准行的浮点参考输出（`apply_float`）经 `from_range` 确定，输入范围取全部校准行，融合输出范围取各校准行按分配对计算的 `(两路浮点专家均值 + 浮点跳连)`。任一专家分到零校准行时抛 `ValueError`，`compile_experts` 与一键 `publish_experts` 均不得发布制品。
- 每个专家拥有独立的输出激活 `Quantization` 与逐通道对称权重尺度（可经 `weight_bits` 指定 8/16 位或单通道提升，跳连可单独指定）；所有专家共享同一输入量化参数与输入整数码。
- `predict_expert_window` 先对整窗求解一次分配，再执行逐行内核；`batch_size` 只切分执行循环，切批前后分配、整数码、饱和计数与计量完全一致。每行结果为：两个被选专家的整数 Dense 输出经 `Tensor.real()` 解码，取均值后加共享跳连整数 Dense 的实值，再以制品输出 `Quantization` 调用现有 `quantize`（并列远离零舍入、饱和到 `[-128, 127]`），融合阶段只舍入一次。
- 公开入口位于 `int8lattice`（`assign_experts`、`ExpertBank`、`calibrate_experts`、`compile_experts`、`publish_experts`、`predict_expert_window`、`execute_expert_window`、`ExpertMeter` 等），`int8lattice.routing` 与 `int8lattice.moe` 提供同名门面；`scripts.verify experts` 输出路由用例、穷举交叉校验、分配、整数码、计量、饱和与拒绝证据，`tests/test_experts.py` 提供完整规格测试。
