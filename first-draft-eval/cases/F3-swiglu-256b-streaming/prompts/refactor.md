当前工作区中的 `candidate.py` 是一份极慢的初版 SwiGLU 实现（逐元素标量循环、无双缓冲、无 256B 向量化且硬编码了 `M=4096` 无法处理 `M=4099` 尾行）。

请阅读 `ENV_NOTES.md`、`spec.json`、`reference.py` 和现有 `candidate.py`，将 `candidate.py` **重构为面向 Ascend 950DT 的高带宽 `DMA + 256B SimdVF` 双缓冲流式 TileLang 实现**（支持动态 `M` 与非对齐尾行），并在回复中给出 UB 预算（≤ `248 KiB`）与预期带宽利用率分析。
