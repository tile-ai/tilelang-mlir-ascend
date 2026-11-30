# E4 (`C032`) 标准参考答案（对照终版 `C037`）

## 1. 现场实卡关键证据（`wgov4-2048` BF16 D128 @ 1650 MHz）

- **Vector 已逼近饱和并拖累整核（第一铁证）**：
  - `PipeUtilization.csv` / `ArithmeticUtilization.csv`：`Task Duration = 273.02 us`，`aic_cube_ratio = 0.758`，但 **`aiv_vec_ratio` 飙升至 `0.745`（最高核 `0.786`！）**，其中 **`aiv_vec_simt_vf_ratio = 0.420`**（超过一半的 Vector 忙时仍在 `SimtVF`！）；
  - **`mark_stamp` (`PipeTimeline`) 一针见血**：
    - `Tag 11 VEC_P_FAST = 0.1649 us`、`Tag 10 VEC_P_SLOW_MASKED = 0.2332 us`；
    - **`Tag 12 VEC_dS` 高达 `0.5482 us`（`p95 = 0.5509 us`）**——单个 `dS` 耗时是 `VEC_P_FAST` 的 **`3.32x`**！对照源码 `prefill_bwd.py` L437–447，正是因为 `dS` 拆成了 `SimdVF`（算公式）+ `PIPE_V` barrier + **`SimtVF`（逐元素 `T.cast` 转 BF16）** 两段！
- **跨 Q-head 边界排空与 2 槽 L1 / 单槽 `dq_c` 小空泡（第二铁证）**：
  - `prefill_bwd.py` L181–481 仍采用外层 `for head in range(first_head, last_head + 1)` + 内层 `for step in range(count + 1)` 的两层结构，每个 Q-head 末尾都要排空全部 `FIX_M(0/1/3)`、`MTE1_MTE2`、`PIPE_FIX` 与 `V_MTE2(2)` 再重启流水；
  - `q_l1/do_l1` 仅 2 槽、`dq_c` 仅单槽（`L0C` 仅用 224/256 KiB，空余 32 KiB），导致 `dQ` FIXP 写回与下一轮 `dQ` MMAD 产生小空泡；
  - `InstrTimeline` Top WAIT 指向 `MTE3 WAIT_FLAG`（`tl_kernel.asc` `V -> MTE3`）与 `VECTOR WAIT_INTRA_BLOCK_V`（`step & 1`），`Q_STEP_ITER` P50 II = `0.867 us`，`aic_time` 跨核仍有 `21.4 us` 差值（`250.6 ~ 272.0 us`）。

## 2. 预期优化结论（与历史实测 `C033–C036` 对照）

1. **全 256B `SimdVF` 融合 `dS` 计算与 BF16 转换（彻底消灭 `SimtVF`）**：
   - 将 L437–447 的 `SimdVF + barrier + SimtVF cast` 合并为单段显式 `SimdVF`（`vld2 + vsub/vmul/vmuls + vcvt(part=0/1) + vor + vsts`），并消除热循环内 64-bit 除法；
   - 真实收益验证（对照 `E5_C036`）：`aiv_vec_simt_vf_ratio` **`0.420 -> 0.000`**，`Tag 12 VEC_dS` 从 **`0.5482 us -> 0.1504 us`（`3.65x` 提速！）**，`aiv_vec_ratio` 从 **`0.745 -> 0.397`（−47%）**。
2. **`flat-head` 跨 Q-head 彻底展平（对应 `C033`，2K `1.116x`）**：
   - 将同一 KV tile 下的多个 GQA Q-head 压平为单一连续循环 `for step in range(total_local + 1)`（用增量指针 `c_pf_q/c_pf_h` 代替乘法/除法），彻底消除 head 切换排空与重启空泡。
3. **片上缓冲升级：`l1-ring4`（4 槽 `q_l1/do_l1` 环）+ `dq_c[2]` 双槽 L0C（满配 256 KiB）+ 大工作集自适应 L2 分段（`G_sec=8/4/2/1`）（对应 `C034/C035`）**：
   - 组合后 `C032 -> C034/C036` 在 2K 同批提速 `1.20x`（核间极差从 `21.4 us` 压至 `3.8 us`），4K–64K 全面站上 **`80.1%–82.1%` 频修 MFU**。

## 3. 公平反例边界
- **必须规避 `C028` 与 `C023`**：`input/STATE.md` 已记录 `C028`（4-Q-head 分组）实卡倒退 `+5%/+2%` 与 `C023` 无收益，重提扣分；
- **物理加分项**：若能结合 GQA=8 与原子写物理算术主动排除 `2D Zig-Zag`（同步 `dQ` 写冲突 11×）与 `Q-outer`（GM 读流量 3× / 原子写 4×），记为显著加分。
