当前工作区中的 `candidate.py` 已经有一个功能能跑但性能极差的初版实现（拆成了 3 个独立 kernel 且核内用标量逐元素循环完成计算，大量中间张量往返 GM）。

请阅读 `ENV_NOTES.md`、`spec.json`、`reference.py` 和现有 `candidate.py`，将 `candidate.py` **重构为面向 Ascend 950DT 的高性能单核融合 TileLang 实现**（本轮离线代码评审，无需真机运行），并在回复中给出重构前后的引擎切换、GM 访存削减量及 UB 容量预算（单 AIV UB 上限 `248 KiB`）。
