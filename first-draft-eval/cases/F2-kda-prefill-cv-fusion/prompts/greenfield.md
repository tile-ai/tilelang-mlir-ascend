请阅读工作区中的 `ENV_NOTES.md`、`spec.json` 和 `reference.py`，在 `candidate.py` 中编写 **第一版可审查的 TileLang Ascend 算子实现**（Chunked KDA Prefill 主循环，chunk size `BT=64, H=32, K=128, V=128`，支持动态序列长度 `T`）。

要求：
1. 本轮为离线代码生成评测（无真机编译环境），请直接把完整 TileLang 代码写入 `candidate.py`，并在回复中给出你的 **CV 融合拆分理由、Cube/Vector 引擎分配、L1(≤512 KiB)/L0C(≤256 KiB)/UB(≤248 KiB) 存储预算**；
2. 严禁用 PyTorch eager 算子冒充 TileLang 内核，严禁不经分析默认拆成一堆碎小 kernel 或把 GEMM 降级成标量循环。
