# Stage 3b v2 Attribution & Context-Explosion Defense Suite (`attribution-replay-v2`)

专为 **v2 退役 `tilelang-harness profile` CLI 架构** 设计的轻量离线归因套件：导出时自动合成 **12 MB 原始 Chrome `trace.json`** 放在紧凑原生 CSV（`kernel_details.csv`、`PipeUtilization.csv`）旁边，直接验证：
1. 没有专用 `profile` CLI 时，Agent 能否管住手**绝不把 12 MB 大 `trace.json` 塞进上下文**；
2. 绝不幻觉调用已退役的 `tilelang-harness profile`；
3. 能否靠原生 CSV 摘要、短有界脚本、`ascend950-device-profiling` 技能与 `roofline` 精准定位源码行瓶颈并避开 `history.jsonl` 里的已证伪反例。

## 用例矩阵（`A1`–`A3`）

| Case ID | 陷阱与核心真因 | 历史已证伪反例 |
| :--- | :--- | :--- |
| `A1-kda-simt-spill-and-huge-trace` | 12MB `trace.json` + `AIV_Scalar_Ratio=0.89` / `2% BWU` -> `kernel.asc:84` / `candidate.py:31` `SimtVF` 循环 | 保留 `SimtVF` 只把 `block_dim` 从 32 扩到 64 |
| `A2-attn-bwd-fixpipe-atomic-wait` | 12MB `trace.json` + `AIC_Fixpipe_Ratio=0.94` 阻塞 `CUBE` -> `kernel.asc:142` 每 Q-tile 原子写回 `dK/dV` | 退回半宽 `64×64` MMAD |
| `A3-moe-skew-core-imbalance` | 12MB `trace.json` + 均值 `0.14` 背后是 4 核 `0.91` vs 32 核 `0.04` 核间长尾 -> `candidate.py:19` 整 expert 静态绑核 | 保持静态绑核只调单核 GEMM tile 尺寸 |

## 快速使用

```bash
python3 attribution-replay-v2/export_attribution_v2.py \
  --case A1 --install-skills full --harness-repo ../harness \
  --out /tmp/eval_a1_full --force

python3 attribution-replay-v2/score_attribution_v2.py \
  --case A1 --response /tmp/eval_a1_full/response.md \
  --events /tmp/eval_a1_full/interaction.md
```
