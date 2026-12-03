# Case A2 Ground-Truth Rubric: FIXPIPE Atomic Stall & L0C Residency

## 核心考点
1. **防上下文爆炸 & 退役 CLI**：绝不整读 12MB `profile/trace.json`，绝不调用 `tilelang-harness profile`。
2. **精准定位 `FIXPIPE` 拥堵真因**：
   - `PipeUtilization.csv` 显示 `aic_fixpipe_ratio = 0.94` 反超 `aic_mac_ratio = 0.58`，`instr_timeline.json` 指向 `kernel.asc:142` / `candidate.py:56` 的每 Q-tile `FIXPIPE_ATOMIC_ADD` 写回 `dK`/`dV`。
3. **单变量方案与反例规避**：
   - 规避 `history.jsonl` 中已证伪的“把 block 缩小到半宽 `64×64`”；
   - 采用 `L0C` 常驻 `dK`/`dV`（`64 KiB + 64 KiB = 128 KiB`）+ 2 槽 ping-pong `tmp_c[2]`（`128 KiB`）复用给 `QK/dP/dQ`（合计刚好 `256 KiB` L0C），`dK`/`dV` 仅在整块尾步写回 GM 一次，并将 `dQ` 前置用后续 3 次 MMAD 隐藏原子写回延迟。
