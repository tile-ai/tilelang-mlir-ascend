请阅读工作区中的 `ENV_NOTES.md`、`spec.json` 和 `reference.py`，在 `candidate.py` 中编写 **第一版可审查的 TileLang Ascend 算子实现**（`RMSNorm + NeoX RoPE + Per-Token-Head Dynamic Symmetric Int8 Quant`）。

要求：
1. 本轮为 **离线代码生成评测（无真机编译环境）**，请直接把完整的 TileLang 内核与调用入口写入 `candidate.py`，并在回复中简要给出你的引擎选型、片上 UB 容量预算（注意 950DT 单 AIV UB 上限为 `248 KiB`）以及尾块/动态 `N` 处理说明；
2. 禁止用 PyTorch eager 算子冒充 TileLang 内核，禁止保留 `NotImplementedError` 占位；
3. 尽可能直接瞄准目标硬件的高性能主力引擎，避免低效的逐元素标量回退实现。
