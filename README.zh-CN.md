<div align="center">

# TileLang Harness

**面向 [TileLang](https://github.com/tile-ai/tilelang) 前沿算子研发的轻量化、多后端工程底座。**

防漂移评测与精度门禁 · 离线 Roofline 与可插拔知识库 · 目标专属 Profiling 技能 · 可选远程环境 MCP 与批量编排。

[English](README.md) · [简体中文](README.zh-CN.md) · [解决什么问题](#为什么需要-tilelang-harness) · [架构总览](#架构总览) · [提供哪些工具](#核心工具清单) · [硬件支持](#硬件后端支持) · [快速上手](#快速上手) · [架构设计文档](docs/architecture.zh-CN.md)

</div>

---

## 为什么需要 TileLang Harness？

在长达几十轮的真实前沿 GPU/NPU 算子研发中（动态 shape、非对齐尾部、多阶段融合、逼近硬件 Roofline），开发者与 Coding Agent 面临两类最顽固的失真问题：

1. **基线与真相漂移（Baseline & Truth Drift）**：开局未对齐功能/动态 shape/容限契约，调优中途无意放宽精度、未按真实整网规则初始化输出 buffer、缺少清 Cache 或时钟稳定性校验，甚至顺手改动评测脚本导致“虚假加速”。
2. **优化方向漂移（Direction & Search Drift）**：缺乏 Roofline 理论上限锚定导致盲目猜参数、难以从几百 MB 硬件 profiler dump 中定位源码行瓶颈，或在跨会话与多 Agent 并行时反复重踩已证伪的微架构死胡同。

**TileLang Harness** 用极轻的工程骨架同时守住“不搞错基线”与“不搞错方向”，且不引入繁琐审批流程，也不强行把真实设备 Tensor 塞进脱离实战的 CLI 壳子：

- **自然四阶段主线，零审批官僚**：保留算子研发最自然的四个阶段——**明确任务（Define）→ 冻结标杆（Freeze Baseline）→ 迭代优化（Iterate）→ 完整验收（Deliver）**，用轻量 JSON 检查点取代厚重的手填 Markdown 审批流。
- **原生 Python 评测，贴合真实算子脚本**：精度验证、同批 AB/BA 计时与按需 `--profile` 采集留在开发者熟悉的 `bench_<op>.py` 脚本中，直接操作原生 PyTorch / 加速器 Tensor；底层通过极薄评测库（`tilelang_harness.bench`）与标准模板（`bench_template.py`）用代码强执行考卷防篡改校验与“精度全过才计时”门禁。
- **聚焦的纯离线 CLI 工具**：仅将脱离设备进程、且模型容易出错的确定性能力做成无状态 CLI（`tilelang-harness`）——**Roofline 算术**与**可插拔知识检索与沉淀**（以及延迟晋升 `promote`）。深度硬件归因留给原生 `--profile` 采集与目标专属 Profiling 技能，不在核心层做脆弱的二次解析。
- **核心零厂商泄漏**：核心 Python 包不含任何厂商 SDK 导入或硬件假设；所有后端适配、硬件参数表、专项技能与示例均隔离在 `targets/<name>/`。
- **面向多算子并行与“本地 Agent + 远程多环境”真实研发场景**：所有运行日志与产物统一收口于 `.tilelang-harness/<project>/runs/<run-id>/`，彻底避免同仓多算子 × 多 Agent 写冲突；并提供可选的远程环境 MCP 架构规范，让本地 Agent 有序调用多台远程算力环境，告别野蛮的裸 SSH 拼接。

---

## 架构总览

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  工作流与指导层（通过 `npx` 按需安装）                                        │
│  • 标准模式（默认轻约束）：Define → Freeze Baseline → Iterate → Deliver       │
│  • 可选经验沉淀 · 可选 Autopilot 模式（强约束全节点编排，--with-autopilot）    │
└──────────────────────────────┬────────────────────────────────┬────────────┘
                               │                                │
           【设备进程内原生操作 Tensor】            【纯 CPU 无状态离线 CLI】
                               ▼                                ▼
┌─────────────────────────────────────────┐  ┌───────────────────────────────┐
│  标准评测模板 + 极薄 Python 评测库       │  │  离线确定性 CLI 工具           │
│  `bench_template.py` + `tilelang_harness│  │  `tilelang-harness <verb>`     │
│  .bench`                                │  │  • `roofline`: 算 MFU/BWU/上限│
│  • 考卷 SHA-256 防篡改校验               │  │  • `kb`: 可插拔检索与沉淀      │
│  • 精度全过前置门禁 + 整网一致 buffer    │  │    (local / 自定义 RAG / none)│
│  • 同批 AB/BA 计时 + 清 Cache + 时钟检查 │  │  • `promote`: 独立复核后晋升   │
│  • `--profile` 采集 + 自动记账与 best    │  │    `best.json`/`group_best`   │
└───────────────────┬─────────────────────┘  └──────────────┬────────────────┘
                    └──────────────────┬────────────────────┘
                                       ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  硬件行为抽象层 → 可插拔硬件后端适配层（`targets/<name>/target.json`）         │
│  `ascend`（可用）· `cuda`（占位槽）· `rocm`（占位槽）· `_template`（脚手架）   │
└────────────────────────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────────────────┐
│  严格按需开启的可选扩展（绝不绑架本地默认路径）                               │
│  • 远程环境 MCP（远期规划）：本地 Agent 规范探测/同步/提交/回收多台远程环境    │
│  • Autopilot 模式：面向批量多算子流水线的强约束全节点队列、worktree 与预算账本 │
└────────────────────────────────────────────────────────────────────────────┘
```

完整的分层架构、硬件行为抽象接口、`bench` 评测库设计、统一运行目录与可选扩展方案，请直接阅读详细架构设计文档：**[docs/architecture.zh-CN.md](docs/architecture.zh-CN.md)**（[English](docs/architecture.md)）。

---

## 核心工具清单

| 组件 | 形态 | 解决的具体问题 |
| --- | --- | --- |
| **`npx tilelang-harness`** | 跨平台 Node.js CLI | 面向 Codex / Claude Code / Antigravity / `.agent` 的安装与生命周期管理（`init`、`targets`、`doctor`、`upgrade`、`rollback`、`uninstall`）。 |
| **`bench_template.py` + `tilelang_harness.bench`** | Python 模板 + 极薄进程内评测库 | 在真实 `bench_<op>.py`（并支持 `pytest` 复用）中一体化完成考卷哈希校验、全量精度门禁、清 Cache/稳频/AB-BA 计时与 `--profile` 采集，并自动记录至 `.tilelang-harness/<project>/runs/<run-id>/history.jsonl`。 |
| **`tilelang-harness roofline`** | 离线 Python CLI | 基于 `targets/<name>/hardware/` 确定性计算多引擎 Roofline、MFU、BWU 与受限资源，消除模型心算偏差。 |
| **`tilelang-harness kb`** | 可插拔 Python 模块与 CLI | 统一 `KnowledgeBackend` 检索与沉淀接口，支持内置 `local`、用户自定义 RAG/向量库插件，或 `none`（外部 MCP）。详见 [docs/custom-kb.md](docs/custom-kb.md)。 |
| **`tilelang-harness promote`** | 离线 Python CLI | 面向延迟晋升模式，在独立复核完成后将指定的历史评测记录晋升为 `best.json` / `group_best.json`。 |
| **远程环境 MCP** *（远期规划）* | 可选 MCP 传输层边界 | 解决“本地挂 Agent、远程挂多套硬件环境”的规范调用问题（环境探测、增量同步、带设备锁提交、紧凑结果回传），替代野蛮裸 SSH。 |
| **Autopilot 模式** *（可选）* | `--with-autopilot` / `tilelang_harness.autopilot` | 面向小模型或高吞吐批量算子流水线的强约束全节点编排模式（含项目记录、搜索树队列与 worktree 隔离）。 |

---

## 硬件后端支持

保持严格诚实的后端支持矩阵——不写未验证的伪适配或臆测硬件峰值表，也不引入脱离 TileLang 实际编译目标的虚拟 CPU 后端（核心库单元测试通过内部测试夹具独立覆盖）：

| 后端 | 状态 | 能力范围 | 说明 |
| --- | --- | --- | --- |
| `ascend` | **Active** | 运行时钩子、Roofline、知识库 | 华为昇腾 NPU 参考硬件包（`targets/ascend/`：适配器、硬件表、基线仓表、微架构知识卡、技能与示例） |
| `cuda` | **Placeholder** | — | 社区开放占位槽（`targets/cuda/`）— [单 PR 接入指南](docs/adding-a-target.md) |
| `rocm` | **Placeholder** | — | 社区开放占位槽（`targets/rocm/`）— [单 PR 接入指南](docs/adding-a-target.md) |
| `_template` | **Scaffold** | — | 标准新后端脚手架（`targets/_template/`） |

随时可通过 `npx github:tile-ai/tilelang-harness targets` 查看已发现后端。调用占位后端会明确提示并返回错误，绝不静默伪造数据。

---

## 快速上手

### 1. 一步安装 CLI 和 Agent 技能（Node.js 18+）

在交互式终端运行一次：

```bash
npx github:tile-ai/tilelang-harness
```

向导先让你选择**技能**的安装范围（Global 或 Local）和宿主。确认后，它将本次运行的同一版本 CLI 安装到 npm 的全局目录，再写入所选技能。之后可以直接运行 `tilelang-harness`。首次安装就需要 Ascend 技能时，使用 `npx github:tile-ai/tilelang-harness setup --target ascend`，仍会进入向导。

无人值守安装可以直接指定技能范围和宿主：

```bash
npx github:tile-ai/tilelang-harness setup --local --dir /path/to/repo --host codex --target ascend
```

批量工作流可追加 `--with-autopilot`。CLI 已装好后，可用 `tilelang-harness init` 给其他项目配置技能。

### 2. 运行离线分析（`tilelang-harness`）

npm 命令使用当前环境的 Python 3.10+ 执行包内模块。

纯 Python 容器中可复制已安装的 optimize 技能的完整 `runtime/` 目录，把其中的 `python/` 加入 `PYTHONPATH`，再运行 `python -m tilelang_harness kb --query roofline`。同一入口也支持 `roofline` 和 `promote`。

```bash
tilelang-harness kb --query roofline
```

所有离线 CLI 输出统一 JSON 信封 `{"operation","target","ok","result","error"}`，并自动按项目与运行实例隔离落盘至 `.tilelang-harness/<project>/runs/<run-id>/history.jsonl`（`--project` 默认 `_adhoc`；`--run` 默认进程唯一 ID；可用 `--no-history` 关闭）：

```bash
# 1. 计算目标后端的 Roofline MFU / BWU 与受限类型
tilelang-harness roofline --target ascend --device <device-id> \
  --ops 1000000000 --bytes-moved 40000000 --duration-ms 2.5

# 2. 通过可插拔知识库检索、阅读与沉淀（默认 local）
tilelang-harness kb --query "roofline" --limit 10
tilelang-harness kb --read "core/foundations/eval-invariants.md"
tilelang-harness kb --target ascend --distill '{"title":"对齐 Cache Line","kind":"pattern","summary":"避免尾块跨行访存"}'

# 接入自有 RAG / 向量库，或在使用外部知识 MCP 时关闭内置 KB：
TILELANG_HARNESS_KB_BACKEND="my_rag:create_kb" tilelang-harness kb --query "tiling"
TILELANG_HARNESS_KB_BACKEND=none tilelang-harness kb --query "tiling"
```

---

### 运行设备评测

使用 `--target ascend` 安装本地 Codex 技能后，激活算子的 Python 环境，在算子工作目录运行模板。

```sh
skill="$PWD/.agents/skills/tilelang-optimize"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$skill/runtime/python${PYTHONPATH:+:$PYTHONPATH}"
cp "$skill/templates/bench_template.py" "$skill/templates/candidate.py" .
python bench_template.py --target ascend --device npu --freeze
python bench_template.py --target ascend --device npu --profile
```

## 关联文档与测试

- **[详细架构设计文档（中文）](docs/architecture.zh-CN.md)** / **[Architecture Spec (EN)](docs/architecture.md)** — 四阶段主线、`tilelang_harness.bench` 模板与辅助库、离线 CLI、硬件行为抽象层、可插拔 KB、远程环境 MCP 与 `.tilelang-harness/` 目录规范。
- **[新增硬件后端指南](docs/adding-a-target.md)** — 基于 `targets/_template/` 与一致性测试单 PR 接入 CUDA / ROCm / 其他加速器。
- **[自定义知识库指南](docs/custom-kb.md)** — 接入自定义 RAG / 向量库或外部知识 MCP。
- **[开发路线图](docs/ROADMAP.md)** — 后续演进计划。

运行全量测试：

```bash
npm test && python3 -m pytest -q
```
