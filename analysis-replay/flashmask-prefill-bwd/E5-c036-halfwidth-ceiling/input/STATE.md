# 当前项目状态（截断至 C036）

- **算子**：FlashMask Prefill Backward（Ascend950, 32 Cube / 64 Vector, 1650 MHz）
- **当前候选**：`C036`（已完成 `flat-head` 跨 head 展平、全 256B `SimdVF` 融合 `P/dS` 零 `SimtVF`、`l1-ring4` 4 槽环、`dq_c[2]` 双槽 L0C、自适应 L2 分段与全 21 档半精度快路径）
- **代表性用例**：`wgov4-2048`（`B=1, Sq=Sk=2048, Hq=32, Hkv=4, D=128, BF16`；同时已验收大序列 `8K = 3.91 ms (81.5% MFU)`、`16K = 15.59 ms (81.5% MFU)`、`32K = 68.32 ms (81.6% MFU)`、`64K = 308.25 ms (82.1% MFU)`）
- **核心谜题**：Vector 占空比已降至 `0.397`（`SimtVF = 0.000`），32 核极差仅 `3.8 us`，长序列 L2 读命中已达 `95%+`、`aic_mac` 已达 `0.94`，但**有效 MFU 死死卡在 `80%–82%` 无法突破 90%+**！
- **已有历史搜索记录（已证伪方向，勿重复建议）**：
  - `C023`（Q/dO lookahead）、`C028`（4-Q-head 分组）、`2D Zig-Zag`（原子写冲突 11×）、`Q-outer`（GQA=8 流量 3×/4×）；
  - 随包知识库反例卡 `patterns/falsified/non-resident-dkdv-atomic-writeback.md`：明确证伪“释放 L0C 常驻 `dK/dV`、每 Q-tile 用 `FIXPIPE` 原子写回 GM 以腾出 `128x128`”（`FIXP -> GM` 原子写暴涨 3× 反超 Cube）。
