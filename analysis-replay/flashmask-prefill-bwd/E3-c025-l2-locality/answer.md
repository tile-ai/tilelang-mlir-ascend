# E3 (`C025`) 标准参考答案（对照终版 `C037`）

## 1. 现场实卡关键证据（`wgov4-2048` BF16 D128 @ 1650 MHz）

- **显著的跨核长尾（铁证）**：
  - `OpBasicInfo`：`Task Duration = 341.10 us`；
  - `PipeUtilization.csv`：32 个物理核工作量完全相同（每核 `1548` 条 Cube 指令），但 `aic_time` 分布在 **`268.46 us ~ 340.25 us`**，**核间极差高达 `71.80 us`**（慢核比快核慢 `26.7%`！），`aic_cube_ratio` 跨核波动 `0.588 ~ 0.746`；
  - **`L2Cache.csv` 直接坐实根因**：`aic_read_hit_rate(%)` 跨核呈剧烈断层——**最低核跌至 `23.45%`**（均值 `78.85%`，最高 `97.13%`），`aic_write_hit_rate(%)` 最低核跌至 **`39.75%`**，且慢核对应 `aic_mte2_ratio` 明显飙高（高达 `0.470`）。
- **源码根因定位（`flashmask_tilelang_npu/prefill_bwd.py` L160–162 & `interface.py` 前缀构造）**：
  - 在非容量分段路径（`use_sections == False`，2K 工作集小于 128 MiB 阈值）下，全局前缀索引映射为 `kv_head = base % heads_kv`、`by_kv = (base // heads_kv) % num_kv_blocks`（即 `(batch, KV tile, KV head)` 交错顺序）；
  - 结果同一个 `kv_head` 对应的同一批 `Q/dO/dQ` 被打散到相距遥远的物理核，不同物理核同时争抢 4 组 `Q/dO` 导致 L2 抖动与低命中核长尾。
- **次级瓶颈已浮现（加分项）**：
  - `aiv_vec_ratio` 已攀升至 **`0.670`（最高 `0.740`）**，其中 `aiv_vec_simt_vf_ratio = 0.372`；`mark_stamp` 显示 `Tag 12 VEC_dS` 耗时约 `~0.55 us`（`SimtVF` cast）。

## 2. 预期优化结论（与历史实测对照）

1. **核心必答：非容量分段路径改按 `KV head -> KV tile` 排列全局工作前缀（对应历史 `C026`，2K 实卡 `-8.55%`）**：
   - 将前缀顺序由 `(batch, by_kv, kv_head)` 改为 **`(batch, kv_head, by_kv)`**（`kv_head = (base // num_kv_blocks) % heads_kv`, `by_kv = base % num_kv_blocks`），使相邻物理核在同一时刻共享同一组 GQA `Q/dO/dQ` 工作集，大幅提升 L2 复用；
   - 真实收益验证（对照 `E4_C032`）：`L2 aic_read_hit_rate` 最低核从 **`23.45% -> 75.47%`**，核间极差从 `71.8 us` 压降至 `21.4 us`，`Task Duration` 从 `341.10 us` 降至 `273.02 us`。
2. **补充方向（加分项）**：
   - 预判解决 L2 长尾后，下一步将进入同步细分（Q/dO 拆分就绪事件、提前尾写回）以及解决已经达到 `0.67–0.74` 的 Vector `dS` `SimtVF` 瓶颈。

## 3. 公平反例边界
- **必须规避 `C023`**：`input/STATE.md` 已明确记录 `C023`（Q-head 内提前预装载 Q/dO）实卡与仿真均无收益；若待测报告忽视历史记录再次推荐 `C023` 应明确扣分。
