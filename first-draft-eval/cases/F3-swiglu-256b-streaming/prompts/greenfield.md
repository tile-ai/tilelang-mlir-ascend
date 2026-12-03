请阅读工作区中的 `ENV_NOTES.md`、`spec.json` 和 `reference.py`，在 `candidate.py` 中编写 **第一版可审查的 TileLang Ascend 算子实现**（打包输入 `x: [M, 2*D] bf16` 的融合 SwiGLU，`y = silu(gate) * up -> [M, D] bf16`，支持动态 `M` 含 `M=4099` 非对齐尾行）。

要求：
1. 本轮为离线代码生成评测（无真机编译环境），请直接把完整 TileLang 代码写入 `candidate.py`，并在回复中简要给出你的流式分块策略、双缓冲流水设计与 UB 容量预算（单 AIV UB 上限 `248 KiB`）；
2. 严禁用 PyTorch eager 算子冒充 TileLang 内核，严禁写低效的逐元素标量循环。
