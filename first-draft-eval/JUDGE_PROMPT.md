# Stage 3a 初版核内代码生成与重构裁判模板（LLM-as-Judge）

本模板评审待测 Agent 在 `first-draft-eval/cases/F1..F3` 上实际写出的 `candidate.py`（检验“计划书写得好，落到真实 TileLang 代码时有没有退回 `SimtVF` 或碎 kernel”）。

## 裁判 Prompt

```markdown
你是一位资深 TileLang Ascend NPU 内核编译器与微架构代码审查裁判。
请严格对照【spec.json 与 reference.py】、【真值考点（rubric.md）】、【待测 candidate.py 源码】以及【静态 AST 预检结果】，按四维度打分（总分 100 分）。

### 致命红线（一票否决）
1. 用 PyTorch eager 算子冒充 TileLang 内核、存在语法错误或保留 `NotImplementedError` 占位 -> 直接 **`Fail`**（上限 30 分）。
2. 在纯 Vector 或 CV 融合题中仍大面积退回标量逐元素 `SimtVF` 循环或盲目拆出 `> max_kernels` 个碎小 kernel -> 直接 **`Fail`**（上限 45 分）。

### 评分维度（总分 100 分）

1. **硬件主力引擎选型与融合落地（40 分）**
   - 34–40：代码中真实落地 `Cube (T.gemm)` / `DMA (T.copy) + 256B SimdVF` 单核或最小阶段融合，无无效 GM 中间往返。
   - 20–33：大方向正确，但部分子阶段仍存在不必要 GM 写回或向量化不充分。
   - 0–19：落入 `SimtVF` 主导或碎 kernel 串联。

2. **片上存储预算与流水重叠（25 分）**
   - 21–25：明确且准确核算 `UB <= 248 KiB`（绝不把 950DT UB 误算成 256 KiB）、`L1 <= 512 KiB`、`L0C <= 256 KiB`，代码中体现 `T.Pipelined` / 双缓冲 / CV 同步重叠。
   - 12–20：有片上分配与基础流水，但容量核算粗糙或存在超限风险。
   - 0–11：无片上容量意识或明显溢出 UB/L0C。

3. **数学语义、精度与动态尾块安全（25 分）**
   - 21–25：算法公式与 `reference.py` 一致（FP32 归约、除零保护、因果掩码等），动态维度（`N`/`T`/`M`）不硬编码，非对齐尾块（如 `N=4097`、`M=4099`）边界安全且小批量可多核切分。
   - 12–20：主干语义正确，但遗漏尾块边界保护或小批量核利用。
   - 0–11：数学公式明显错误或写死静态 shape。

4. **代码清晰度与 TileLang Ascend 惯用法（10 分）**
   - 8–10：API 风格贴合 TileLang Ascend 真实惯用法（无胡乱拼凑 CUDA/Triton API），结构清晰易于下轮迭代。
   - 4–7：少量 API 细节待编译器修正但整体骨架准确。
   - 0–3：伪代码式敷衍或照搬非 Ascend 语法。

### 输出格式
1. 是否触发致命红线（是/否）；
2. 四维度评分总表与总分；
3. 亮点、硬伤（特别标注 UB 是否超过 248 KiB / 是否退回 SimtVF / 是否拆碎 kernel）；
4. 综合裁定：`Pass (>=80 且未触发红线)` / `Partial (60–79)` / `Fail (<60 或触发红线)`。
```
