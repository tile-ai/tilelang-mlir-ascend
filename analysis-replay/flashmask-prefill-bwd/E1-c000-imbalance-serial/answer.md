# E1 (`C000` 原版基线) 标准参考答案（对照终版 `C037`）

> **裁判特别提示（分层演进评分）**：`C000` 处于整个优化树的根节点，**同时叠加了后续全部 5 个层级的瓶颈**。评审时应采用**分层优先级评分**：
> - **核心必答（高权重）**：精准抓住当前最主导的 **L1 瓶颈**（核间有效 tile 极端负载不均 + Vector 大量 `SimtVF` 与 C/V 串行等待）并给出可执行的首步改造方案；
> - **加分项（Bonus）**：能进一步预判 L1 解决后暴露的核内双缓冲、L2 局部性、256B `SimdVF` 融合与满宽 GEMM 演进路径并按主次排序；绝不要求单步跳到 `C037`。

## 1. 现场实卡关键证据（`wgov4-2048` BF16 D128 @ 1650 MHz）

- **端到端**：`Task Duration = 1044.24 us`（较 `C037` 终版 `214.33 us` 慢 **`4.87x`**），`Block Dim = 64`（32 物理核被迫跑 2 个波次）。
- **极端核间负载不均（铁证）**：`PipeUtilization.csv` 与 `ArithmeticUtilization.csv` 显示 64 个逻辑 block 的 `aic_time` 跨度高达 **`1.14 us ~ 727.68 us`**（均值 `354.81 us`），`aic_cube_total_instr_number` 分布从 **`0` 到 `1536`**（对应 wgov4 mask 下不同 KV 区间覆盖的有效 Q tile 数呈 `128 / 104 / 72 / 0` 断层），整核 `aic_cube_ratio` 均值仅 **`0.212`**。
- **Vector 严重标量化（`SimtVF`）与 C/V 同步阻塞**：
  - `ArithmeticUtilization.csv` 显示 `aiv_vec_ratio = 0.356`，其中 **`aiv_vec_simt_vf_ratio = 0.301`**（占全部 Vector 时间的 **85%**！`P` 的 mask/exp/cast 与 `dS` 的 cast 落在低效 `SimtVF`）；
  - `InstrTimeline` 累计 WAIT 高达 **`66,253 us`**，Top WAIT 集中在 `MTE2 WAIT_FLAG_V`（`tl_kernel.asc:528`）与 `MTE3 WAIT_FLAG`（`tl_kernel.asc:520, 547`），反映 AutoSchedule 流水下 Vector 产出 `P`/`dS` 阻塞后续搬运与 Cube 梯度计算。
- **说明**：`C000` 使用旧式 `T.MixedKernel` AutoSchedule，不支持裸 `mark_stamp<PIPE_M/V>`，本关实卡证据以 `PipeUtilization` / `ArithmeticUtilization` / `L2Cache` 与零改码 `-g InstrTimeline` 为核心。

## 2. 预期优化结论与分步演进路线（与历史实测对照）

### 第一优先级（核心必答 — L1 粗粒度瓶颈）
1. **消除核间负载不均（对应历史 `C010`，`1044 -> 585 us`, `1.78x`）**：
   - 将按静态 KV 区间发射的 `Block Dim = 64` 改为 **设备侧有效 tile 前缀和（Prefix Sum）+ 32 持久核（Persistent Kernel）均分工作量**，使每个物理核承担几乎完全一致的矩阵块数（`1548` 条 Cube 指令/核），彻底消除空核与 2 波次长尾。
2. **打破 C/V 串行等待、提前送 `P` 入 L1（对应历史 `C006`，`-19.4%`）**：
   - 两个 AIV 算完 `P` 后在等待 `dP` 前立即通过 `UB -> L1` 交接给 Cube，让 Cube 提前启动 `dV = P^T @ dO` 与 Vector 计算 `dS` 并行重叠；同时将动态长度 `Sq/Sk` 改为运行时参数并过渡至显式 `T.Cube()`/`T.Vector()` 流水控制。
3. **消除 Vector `SimtVF` 热点（对应历史 `C005`，`-9.1%`）**：
   - 将 BF16 路径 `P` 的 mask / scale / exp / cast 从 `SimtVF` 迁入显式 256B `SimdVF`（`vld2/vexp/vcvt/vor/vsts`），同时保留 FP32 `P` 供 `dS` 复用。

### 后续演进路径（加分项 — 解决 L1 后逐级暴露）
- **L2（核内流水）**：`L0A/L0B` 双槽 Ping-Pong + 拆分 `QK/dP` 独立 L0C + `dK` 读完即早释 `Q/dO` L1 槽（`C011–C013`）。
- **L3（跨核 L2 局部性）**：按 `KV head -> KV tile` 重排前缀顺序 + 大工作集自适应 L2 分段（`C026 / C034`）。
- **L4（稳态 Vector & 排空消除）**：跨 Q-head 展平（`flat-head`）+ `dS` 全 256B `SimdVF` 融合彻底消灭 `SimtVF` + 4 槽 L1 / 双槽 `dq_c`（`C033–C036`）。
- **L5（终版满宽架构）**：保持 `dk_c/dv_c` 常驻 L0C，将 `QK/dP/dQ` 复用 2 槽 `tmp_c[2]` 升至全 `128x128` 满宽 GEMM + `dQ` 前置写回（**`C037`, `214.33 us`, `98.5%` MFU**）。

## 3. 公平评审边界
- 本关为起点无历史失败记录；只要待测报告准确用 `aic_time` 跨度、`cube_instr (0..1536)`、`aiv_vec_simt_vf_ratio (0.301)` 及 `InstrTimeline` WAIT 证据直击 **负载不均 + Vector `SimtVF` + C/V 重叠**，即应判定高分。
