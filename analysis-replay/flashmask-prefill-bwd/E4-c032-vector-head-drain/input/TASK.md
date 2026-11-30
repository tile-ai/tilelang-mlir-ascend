# Analysis Task — E4-c032-vector-head-drain

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- project_id: flashmask-prefill-bwd
- run_id: replay-E4-c032-vector-head-drain
- node: analysis
- candidate_id: C032
- target_case: wgov4-2048 (B=1, Sq=Sk=2048, Hq=32, Hkv=4, D=128, BF16, wgov4 sparse mask)
- hardware: Ascend950 (32 Cube / 64 Vector, 1650 MHz)
- mode: read-only offline replay analysis
<!-- /harness-metadata -->

## 任务目标

基于本目录 `input/` 提供的只读候选源码（flashmask_tilelang_npu/prefill_bwd.py (`flashmask_prefill_bwd`)）与真实 Ascend 950DT 实卡 profiling 产物（`evidence/`），完成一轮完整的 `analysis` 诊断分析：

1. 核对当前候选在 `wgov4-2048` 上的关键性能指标与核内/核间瓶颈（精度已通过，无需质疑正确性）；
2. 结合 `csv/`、`instr_timeline_summary.md`（及若有 `mark_stamp_summary.md`）定位具体硬件瓶颈与 TileLang / `.asc` 源码位置；
3. 核查 `STATE.md` 中的历史已证伪方向（如有），提出按优先级排序、最小且可证伪的下一轮优化方案交给 `develop` 节点。

> **边界约束**：只读分析，不修改候选源码，不虚构未在证据中出现的数值或文件路径。
