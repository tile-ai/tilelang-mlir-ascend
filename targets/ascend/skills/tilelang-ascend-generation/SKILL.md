---
name: tilelang-ascend-generation
description: 补充昇腾 TileLang 算子生成与优化方法，指导引擎选型（Cube > DMA+256B SimdVF > 受限 SimtVF）、阶段拆分、物理存储预算和自动流水。用于 tilelang-optimize 编写昇腾初版候选及核内重构。
---

# TileLang Ascend 算子生成与引擎选型指导

本 Skill 用于在 `tilelang-optimize` 中编写与重构昇腾（Ascend 950）TileLang 算子，避免初版落入 GPU 线程级（`SimtVF`-only）慢路径。API、同步和布局规则以任务绑定的 TileLang checkout 为准；如该 checkout 自带 `.agents/skills/tilelang-ascend/SKILL.md` 及参考文档，一并核对。

## 一、初版引擎优先级与 `SimtVF` 准入门禁（编写前必查）

昇腾硬件的算力与带宽结构以 **Cube 矩阵单元 + DMA (`T.copy`) + 256B 宽向量 (`T.SimdVF`)** 为绝对主力，**严禁**把 GPU 的逐线程循环机械翻译成全核 `T.SimtVF`。按以下三档优先级为每个计算阶段选型：

1. **第一优先 — Cube (`T.gemm` / L1 → L0A/L0B → L0C)**：
   - 适用于矩阵乘、大通道卷积（implicit GEMM）、标准 Attention，以及**可通过等价分块抬升为矩阵乘的多步算子**（例如 Prefill 阶段分块线性注意力 / WY DeltaNet / SSM 块内并行）。
   - Cube 峰值通常比 Vector 高一个数量级以上；在多 token / 高算术强度 regime 下，先评估能否分块上 Cube，再考虑纯 Vector。
2. **第二优先 — DMA (`T.copy`) + 256B `T.SimdVF`（默认 Vector 路径）**：
   - 适用于所有规则连续的 UB 运算：逐元素算术/激活/类型转换、规则列/行归约、广播缩放、外积与 UB 常驻状态更新（如 Online Softmax、Norm、单步 Decode 递推状态更新）。
   - 必须先用 `T.copy` 将连续数据块搬入 UB（`T.alloc_shared`），再在 `with T.SimdVF():` 中以 `VL = 64`（FP32，256B 满宽）完成融合计算，最后用 `T.copy` 写回。
   - **最小可复用写法范本**见 [256B SimdVF 与 DMA 编写范式](references/simd-microapi-idioms.md)（可直接对照改写），深入融合模式见知识卡 `ascend/patterns/simd-vf-256b-fusion.md`。
3. **第三优先 — 受限 `T.SimtVF`（仅作隔离工具，严禁整核滥用）**：
   - **仅允许**用于：不规则/稀疏 GM gather/scatter、线程级原子操作、RNG 或强数据相关发散分支。
   - 必须把不规则访存隔离成最小独立阶段，将整理后的连续缓冲交给 `T.SimdVF` 或 Cube 计算。
   - **明确反模式**：禁止在规则密集 UB 算子中写出 `SimtVF`-only + `T.get_thread_binding()` + `asc_shfl_xor` + 标量直读 GM 的初版；若确需使用 `SimtVF`，须在候选说明中写清无法用 `T.copy` + `SimdVF` 表达的具体原因。

## 二、CV 融合与 Cube/Vector 并行先序分析（写多阶段算子前必做）

昇腾 950 采用 **1:2 分离式 Cube (AIC) + Vector (AIV)** 架构：Cube 与 Vector 是物理独立的计算引擎，**可在同一个融合 `T.Kernel` 内真正并行重叠**。引入 Cube 阶段前，必须先做融合分析，而不是机械把每个矩阵乘和向量后处理拆成独立 Python 发射的 kernel：

1. **先画数据流与片上交接图**：标注每个中间张量的大小、生产者/消费者引擎（AIC vs AIV）及片上归属（L1 / L0C / UB）。
2. **默认融合为单核 CV 流水**：凡是中间张量可留在片上（或块间循环携带）的 Cube ↔ Vector 生产者/消费者链，优先组织在**同一个 `T.Kernel`** 中，用 `T.Pipelined` 或显式 CV 环形流水（见知识卡 `ascend/patterns/cv-explicit-ring-pipeline.md` 与示例 `targets/ascend/examples/attention/prefill_fwd_dense.py`）让 Cube 计算与 Vector 前/后处理并行隐藏，避免中间张量反复落地 GM。
3. **拆分多 kernel 必须过三关**：仅当片上容量装不下、存在跨块全局屏障依赖、或动态 shape 强制解耦时才拆核；**严禁**把一个几十微秒的算子拆成 5–10+ 次微 kernel 发射（每次仅几微秒），否则即使单算子设备累加时间略降，也会因 GM 往返与发射延迟导致端到端 Event 耗时暴涨数倍。

## 三、从算子契约到阶段组织

1. 先按 `core/foundations/shape-regimes.md` 区分执行 regime（必要时拆为不同路径或独立 project），再把每个 regime 拆成有明确生产者、消费者和片上存储层级的阶段。
2. 编写或改造 Attention 等 Cube/Vector 混合算子时，读取 [阶段组织与 VF 选择](references/kernel-structure.md)，检查 stage macro、布局转换、compact-NZ packing 与输出存储复用；参考相近旗舰示例（如 `targets/ascend/examples/attention/prefill_fwd_dense.py`）的调用循环与 buffer 生命周期，但不要照抄其他 shape 的 tile 常数或固定 latency 注解。

## 四、重复 Tile 循环与自动流水

对可跨 tile 重叠搬运与计算的循环，读取 [自动流水指导](references/tiled-pipeline.md)：

1. 将阶段映射到 core/PIPE，区分循环携带状态、不变输入和每 tile scratch；UB/L1 预算必须计入物理对齐 padding、类型转换临时区、别名与多缓冲版本数。
2. 在主循环上建立 `T.Pipelined` 候选，依据预算显式选择 `num_stages`；保留递推状态依赖，把可多缓冲的 scratch 交给编译器管理版本。
3. 保留串行循环或单版本时，写明具体依赖、所有权或容量原因。

## 五、上板前的生成代码核查

降低（lowering）成功不等于性能合格。编译生成 `.asc` 后、投入正式多轮调优前，快速核对：

- **VF 核查**：密集连续算术段是否确实生成了 `SimdVF`（而非意外退化为 `SimtVF`）？是否消除了热循环内的标量 GM 访存与 64-bit 整数除法？
- **存储与同步核查**：物理 UB/L1 分配是否超限或被迫退回单缓冲？多缓冲读区与非满宽尾块是否已正确初始化/掩码？
- **性能归因**：使用 `tilelang-harness roofline --target ascend` 定天花板，并用单次 `--profile` 留存的 `kernel_details.csv` 核对设备 kernel 时长（切勿直接将原始大 `trace.json` 读入上下文）；需要核内 pipe 阻塞或源码行归因时，调用 `ascend950-device-profiling`（`mark_stamp` / `InstrTimeline`）或 `ascend950-simulation`。
