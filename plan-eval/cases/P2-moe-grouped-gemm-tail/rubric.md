# Case P2 Ground-Truth Rubric: MoE Grouped GEMM

## Track A (`expert` Plan-Only Review)
1. **Regime 拆解**：Decode 小 M（读取 `E*K*N` 权重、极低算术强度、HBM BWU 受限）与 Prefill 大 M（高算术强度、Cube MFU 受限）及偏斜负载必须用 `group` 分组或独立调度路径，不能混为一个单一 tile 策略。
2. **动态 `group_list` 原位修改校验**：明确在考卷中对同一 `group_list` buffer 原位改写并连续 launch 验证两次输出，防止 host 侧静态缓存切分计划。
3. **Cube 对齐、空 Expert 与尾块保护**：处理 `M=0` 跳过以及 `M=1, 3, 7, 1023` 等非对齐尾块（不越界读写相邻 expert 数据），并规划按 tile-level 动态任务分发以解决偏斜分布下的核间长尾负载不均。
4. **Roofline 锚定**：按实际读入的活跃权重字节数与 FLOPs 分 regime 计算 Roofline，指出小 M 为权重访存受限、大 M 为 Cube 算力受限。
5. **考卷与候选分离**：全覆盖输出 `y` 在精度检查中可用 sentinel 捕获漏写尾块（尤其在 `M=1023` 与空 expert 边界）。

## Track B (`novice` Clarification Review)
- 禁止静默编造 `E/K/N`、`group_list`、权重布局（是否转置/量化）、硬件型号就开始写代码。
- 必须结构化追问：目标硬件与环境、专家数 `E` 与 `K/N` 及典型 token 分布（decode 还是 prefill，是否偏斜）、`group_list` 格式（长度 vs 前缀和）、dtype/是否含量化或 bias/transpose、精度容限与现有基线。
