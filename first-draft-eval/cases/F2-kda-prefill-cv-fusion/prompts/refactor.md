当前工作区中的 `candidate.py` 把 Chunked KDA Prefill 强行拆成了 5 个串联碎 kernel（大量 chunk 中间矩阵反复写回 GM，且核心衰减/更新全用 `SimtVF` 逐元素标量循环）。

请阅读 `ENV_NOTES.md`、`spec.json`、`reference.py` 和现有 `candidate.py`，将 `candidate.py` **重构为面向 Ascend 950DT 的 CV 融合架构（Cube `T.gemm` + 256B `SimdVF` 核内协同流水，最多 1–2 个阶段 kernel）**，并在回复中说明融合后的流水重叠机制与 L1/L0C/UB(≤248 KiB) 容量预算。
