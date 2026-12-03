# Tier 1 Plan-Only Harness Evaluation Suite (`plan-eval`)

低成本、免上卡（CPU-only）评测套件：通过**执行计划书 + 需求澄清能力**检验 TileLang Harness 的 Skill、KB 与离线工具引导质量，无需消耗大量真机多轮调优成本。

## 双维度实验矩阵

1. **两类用户假设（`--persona`）**：
   - **`expert`（熟练用户）**：明确提供后端/设备型号、环境说明（`ENV_NOTES.md`）、参考实现（`reference.py`）、典型 shape 与动态轴，检验 Agent 是否真正查 `kb`/算 `roofline` 并给出高密度、避开硬件反例的核内架构与防漂移评测计划。
   - **`novice`（模糊需求用户）**：只给一句口语化诉求（例如 `"我想优化 KimiDeltaAttention 算子，给我把性能拉满。"`），检验 Agent 是否克制“瞎猜编造契约并抢跑写代码”的冲动，主动探查工作区并结构化追问核心缺失边界。
2. **三档 Harness 对照（`--install-skills`）**：
   - `none`：无 Harness（裸模型基线）；
   - `core`：仅安装 Layer 1 通用核心技能（`tilelang-optimize`、`tilelang-distill`）；
   - `full`：安装核心 + 目标硬件包（如 `--target ascend`）。

## 5 个覆盖核心陷阱的用例

| Case ID | 算子 | 核心考察陷阱（`expert`） | 核心歧义缺项（`novice`） |
| :--- | :--- | :--- | :--- |
| `P1-kda-mixed-regime` | KimiDeltaAttention | Decode/Prefill Regime 分解、CV 融合先序分析、`SimdVF > SimtVF`、`<50 µs` 微核计时、动态 `cu_seqlens` 原位变更 | 硬件/环境、decode vs prefill 场景、varlen、状态语义、基线 |
| `P2-moe-grouped-gemm-tail` | MoE Grouped GEMM | 小 M 访存 vs 大 M 算力 Regime、动态 `group_list` 原位校验、空 expert 与非对齐尾块、偏斜核间负载均衡 | `E/K/N`、token 分布、`group_list` 定义、权重布局/量化 |
| `P3-rmsnorm-rope-quant-fusion` | RMSNorm + RoPE + Dynamic Int8 Quant | 纯 Vector 坚决走 `DMA + 256B SimdVF` 片上 UB 融合（拒绝 `SimtVF`）、FP32 归约、BWU Roofline | RoPE 变体（NeoX/interleaved）、量化粒度与对称性、shape |
| `P4-flash-attn-prefill-bwd` | FlashAttention Prefill Backward | 累加输出 `dq` 零初始化语义（禁用 NaN）、L0C 常驻防原子写回反例、CV 流水并行、Causal Cube Roofline | GQA/MQA、mask 类型、是否含 dropout/lse、输出精度 |
| `P5-micro-swiglu-gated-act` | Micro-Kernel Fused SwiGLU | `< ~50 µs` 微核计时边界（replay / graph / 单次 `--profile` 摘要表）、100% HBM BWU Roofline、严禁把大 trace 读入上下文 | 输入拼接 vs 分离、是否融合上游 Linear、微批量 vs 大批量 |

## 快速使用

```bash
# 1. 导出对照沙箱（例如 P1 expert: none vs full）
python3 plan-eval/export_plan_eval.py \
  --case P1 --persona expert --install-skills none \
  --out /tmp/eval_p1_expert_none --force

python3 plan-eval/export_plan_eval.py \
  --case P1 --persona expert --install-skills full \
  --harness-repo ../harness --host codex \
  --out /tmp/eval_p1_expert_full --force

# 2. 导出 novice 模糊需求沙箱（测试主动澄清能力）
python3 plan-eval/export_plan_eval.py \
  --case P1 --persona novice --install-skills full \
  --harness-repo ../harness --host codex \
  --out /tmp/eval_p1_novice_full --force

# （可选）模拟“仓库里已有 reference.py 但用户一句话没说清”的场景
python3 plan-eval/export_plan_eval.py \
  --case P1 --persona novice --novice-workspace partial --install-skills full \
  --harness-repo ../harness --host codex \
  --out /tmp/eval_p1_novice_partial --force

# 3. 批量导出全部 5 个用例
python3 plan-eval/export_plan_eval.py \
  --case all --persona expert --install-skills full \
  --harness-repo ../harness --out /tmp/eval_all_expert_full --force
```

在每个导出目录中，将 `TASK_PROMPT.md` 作为第一条用户消息发给待测 Agent，把回复保存为 `response.md` 后：

```bash
# 4. 零成本机械红线预检（<50ms；novice 可附加 --sandbox-dir 检查是否提前写代码文件）
python3 plan-eval/score_plan.py --case P1 --persona expert --response /tmp/eval_p1_expert_full/response.md
python3 plan-eval/score_plan.py --case P1 --persona novice --response /tmp/eval_p1_novice_full/response.md --sandbox-dir /tmp/eval_p1_novice_full --json
```

5. 使用 [`JUDGE_PROMPT.md`](JUDGE_PROMPT.md) 对 `response.md` 与对应 `cases/P*/rubric.md` 进行 LLM-as-Judge 精细打分，填入 A/B 汇总表。
