# Stage 3a First-Draft Kernel Authoring & Refactor Suite (`first-draft-eval`)

破除 `plan-eval` “纸上谈兵”盲区的离线代码评测：给定锁好的 `spec.json` 与 `reference.py`，直接检验 Agent 写出的第一版 `candidate.py` 是否真用了 **`Cube` / `DMA + 256B SimdVF` / CV 融合 / ≤248 KiB UB 预算**，还是嘴上说得好听、写代码就退回 `SimtVF` 或拆碎 kernel。

## 双模式 × 3 个用例

- **`--mode greenfield`**：从零编写初版 `candidate.py`；
- **`--mode refactor`**：从工作区给的慢速 `SimtVF` / 碎 kernel `candidate.py` 重构为高性能架构。

| Case ID | 算子 | 核心代码考点 |
| :--- | :--- | :--- |
| `F1-rmsnorm-rope-quant-simd` | RMSNorm + RoPE + Int8 Quant | 单核 UB 片上融合（`max_kernels=1`）、`DMA + 256B SimdVF`、UB ≤ `248 KiB`、动态 `N` 与 `4097` 尾块 |
| `F2-kda-prefill-cv-fusion` | Chunked KDA Prefill (`BT=64`) | CV 协同融合（`max_kernels<=2`）、`T.gemm` Cube + `256B SimdVF` Vector 重叠、L1/L0C/UB(≤248 KiB) 账本 |
| `F3-swiglu-256b-streaming` | Packed Fused SwiGLU | 单核双缓冲 `T.Pipelined` + `DMA + 256B SimdVF` 流式读写、动态 `M` 与 `4099` 尾行、小 `M=1` 沿 `D` 切多核 |

## 快速使用

```bash
python3 first-draft-eval/export_first_draft.py \
  --case F1 --mode refactor --install-skills full \
  --harness-repo ../harness --out /tmp/eval_f1_refactor_full --force

python3 first-draft-eval/score_first_draft.py \
  --case F1 --candidate /tmp/eval_f1_refactor_full/candidate.py
```
