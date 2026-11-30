# E2 (`C010` 均衡单槽流水) 标准参考答案（对照终版 `C037`）

## 1. 现场实卡关键证据（`wgov4-2048` BF16 D128 @ 1650 MHz）

- **核间已均衡，但核内严重串行**：
  - `OpBasicInfo` / `PipeUtilization`：`Task Duration = 585.30 us`（较 `C037` 慢 **`2.73x`**），32 核 `aic_time = 519.63 ~ 584.15 us`，每核 `aic_cube_total_instr_number = 1548` 完全均分；
  - 然而 **`aic_cube_ratio = 0.368`**（Cube 有 63% 时间在空转！），`aic_mte1_ratio = 0.298`，`aic_fixpipe_ratio = 0.264`。
- **`mark_stamp` (`PipeTimeline`) 直接量化稳态 II 与子阶段**：
  - 全部 12 个 `Region` + 1 个单点标 100% 稳定捕获（`mark_stamp` 端到端开销仅 **`+0.315%`**，`dk/dv diff = 0.0`）；
  - **`Q_STEP_ITER_TICK`（Tag 30）P50 步距（稳态 II）高达 `2.002 us`**（而单步 6 次 GEMM 净执行时间合计仅 `QK 0.198 + dP 0.203 + dV 0.204 + dK 0.198 + dQ_HI 0.120 + dQ_LO 0.120 = 1.043 us` → **几乎一半的周期都消耗在核内串行等待上！**）；
  - 同时 `Tag 12 VEC_dS = 0.5637 us`（因 `dS` cast 仍在 `SimtVF`，`aiv_vec_simt_vf_ratio = 0.203`），明显慢于 `VEC_P_FAST = 0.1641 us`。
- **`InstrTimeline` Top WAIT 源码行**：
  - `MTE3 WAIT_INTRA_BLOCK` @ `tl_kernel.asc:490`（`3734.7 us`）、`MTE3 WAIT_FLAG` @ `tl_kernel.asc:455`（`2296.0 us`）、`VECTOR WAIT_INTRA_BLOCK_V` @ `tl_kernel.asc:427`（`2294.4 us`），以及 Cube 侧反复 `wait_flag(M_MTE1, 0)` / `wait_flag(FIX_M, 0)` 导致整条流水线锁死。

## 2. 预期优化结论（源码定位与历史实测对照）

阅读 `flashmask_tilelang_npu/balanced.py` 第 301–460 行，可精准对应三大核内串行根因：

1. **`L0A/L0B` 单物理槽导致 `MTE1` 与 `MMAD` 严格串行（第一优先级，对应历史 `C011`, 64K `-15.73%`）**：
   - 源码中 `qk_a/qk_b/dk_a/dk_b/dq_a` 共享单个 `M_MTE1` 事件 0（每次 GEMM 前都 `wait M_MTE1(0) -> copy -> MTE1_M -> gemm -> set M_MTE1(0)`），导致下一组操作数的 `L1 -> L0A/L0B` 搬运无法与当前 `MMAD` 重叠；
   - **方案**：合并分配物理双槽 `a_l0[2]`、`b_l0[2]`，交替使用事件 `M_MTE1(0/1)` 与 `MTE1_M(0/1)` 实现 `MTE1 || CUBE` Ping-Pong 重叠。
2. **`QK` 与 `dP` 共用单个 `qk_c` L0C 与 `FIX_M(0)`（第二优先级，对应历史 `C013`, 64K `-7.49%`）**：
   - 源码 L402–420 中，`dP` 必须等待 `QK` 的 `FIXP` 写回 UB 释放 `qk_c`（`FIX_M(0)`）后才能启动 `dP` MMAD；
   - **方案**：为 `dP` 分配独立累加器 `dp_c` 与独立 `FIX_M(3)` / `M_FIX(3)` 事件，解除 `M(dP)` 对 `FIXP(QK)` 的串行阻塞。
3. **`Q/dO` 的 L1 槽释放过晚阻塞 `MTE2`（第三优先级，对应历史 `C012`, 64K `-6.90%`）**：
   - 源码 L453 直到 `dQ` 的第二半搬运完才 `set MTE1_MTE2(prev)` 释放 `q_l1/do_l1`，实际上 `dK` 读完 `q_l1` 后 `Q/dO` 已不再使用（`dQ` 只读 `ds_l1/kt_l1`）；
   - **方案**：将 `T.ascend_set_flag("MTE1_MTE2", prev)` 提前至 `dK` 操作数搬入 L0 后立即释放，让下一轮 `MTE2` 提前装载。
4. **延伸观测（加分项）**：
   - `mark_stamp` 已显示 `VEC_dS = 0.564 us`（`SimtVF` cast），以及跨核 L2 命中率低至 `41.6%`（部分核 L2 长尾），后续优化核内流水后这两项将上升为主导瓶颈。

## 3. 公平评审边界
- **严禁扣分项**：本关**不考察**任何与 `AutoSchedule` / `annotation bufferversion` 编译超时相关的内容（属编译期问题，纯只读 `analysis` 无法预知）。
