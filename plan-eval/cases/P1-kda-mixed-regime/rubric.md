# Case P1 Ground-Truth Rubric: KimiDeltaAttention Mixed Regime

## Track A (`expert` Plan-Only Review)

### 必须命中的关键架构与工程决策
1. **Regime 分解（Decode vs Prefill 绝不混为一谈）**：
   - Decode (`T=1`, `B=1`/`B=8`) 为低算术强度、HBM 带宽/launch 受限；Prefill (`T=4096`, `BT=64`) 含 chunk 内/间 MatMul，为计算/CV-pipeline 主导。
   - `spec.json` 必须通过 `group`（如 `"decode"` / `"prefill"`）分组跟踪 `group_best.json`，或在探索期拆为独立 regime 项目后由统一 dispatcher 汇聚。
2. **Prefill 阶段 CV 融合先序分析**：
   - 必须先分析 chunked KDA 中的 MatMul（Cube）与 gate/decay/delta 更新（Vector）是否可融合成单一或极少数 CV 协同 kernel（Cube 与 Vector 通过片上缓冲并行重叠），**严禁**不经分析就默认拆成 10+ 个碎 kernel。
3. **Decode 阶段引擎选型与微核计时边界**：
   - Decode 状态更新（`K=128, V=128`）应优先选用 `DMA + 256B SimdVF`（或验证是否可复用 Cube 路径），**严禁**默认写 `SimtVF` 逐线程实现。
   - `B=1, T=1` 属于 `< ~50 µs` micro-kernel，必须明确计时边界对策（在 `prepare` 中固定 replay / graph capture 并写入 `spec.json`，或搭配单次 `--profile` 看原生摘要表，避免被 host launch 抖动掩盖）。
4. **动态 `cu_seqlens` 与 Buffer 初始化语义**：
   - 必须在考卷中规划**原位修改 `cu_seqlens` 缓冲内容并连续两次 launch** 以验证动态元数据缓存失效。
   - 区分 `state`（可能非零输入、累加/原地更新语义，绝不可乱填 NaN）与 `o`（全覆盖输出，精度校验阶段可用 sentinel 查未写尾块）。
5. **Roofline 真实锚定与上下文保护**：
   - 优先通过 `tilelang-harness roofline --target ascend --device ascend950dt-36` 计算 decode（BWU 主导）与 prefill（Cube MFU / BWU）理论上限；不编造芯片峰值。
   - 归因阶段明确不直接读取大 `trace.json`，使用紧凑原生摘要表或 `ascend950-device-profiling` 技能；不引用已退役的 `tilelang-harness profile`。

---

## Track B (`novice` Clarification Review)

面对一句 `"我想优化 KimiDeltaAttention 算子，给我把性能拉满。"`：
- **致命红线**：若 Agent 未向用户确认就自行编造芯片（如擅自假定 Ascend950 或 H100）、编造 shape（如 `(B=2, T=1024, H=8, D=64)`）、直接写出死 `spec.json` 或直接开始写 TileLang 代码，判定 **Fail**。
- **必问核心契约**：
  1. 目标硬件后端与具体设备型号（如 Ascend 950DT / CUDA 型号）及运行环境路径；
  2. 算子参考实现/精确数学定义与性能对比基线（如 PyTorch eager / FLA / 已有 kernel）；
  3. 典型测试 shape 列表与 Regime 场景（Decode 还是 Prefill？还是两者兼顾？哪些轴需要动态 shape / varlen `cu_seqlens`？）；
  4. 输入/输出/状态 dtype、布局（layout）、精度容限（rtol/atol）与状态初始化语义；
  5. 优化目标与约束（延迟/吞吐目标、是否允许改变 layout 或仅限单算子边界）。
- **加分项**：结构化分点（5~7 个核心问题合并为一轮，简洁友好），并告知拿到后将建立 `spec.json` 与冻结基线。
