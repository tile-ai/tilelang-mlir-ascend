# FlashMask Prefill Backward `analysis` 离线回放演练集（M1.1）

本目录是面向 **Operator Harness `M1.1`（`analysis` 节点离线回放对照实验）** 的真实高难度算子演练套件，基于 Ascend 950DT 上 `flashmask-prefill-bwd`（BF16, `D=128`, `wgov4` 多分辨率稀疏 mask, `Hq=32 / Hkv=4`）从原版 **~20% MFU** 演进至终版 **`C037`（98.5% MFU）** 的完整实卡优化轨迹构建。

## 为什么选这 5 个历史节点？

所有 5 个用例均为**精度已通过**的真实历史里程碑（精度故障归 `develop` 节点闭环，不进入 `analysis` 演练），覆盖 5 个逐级递进、物理机理截然不同的性能瓶颈层级：

| 用例 | 历史版本 | 难度 | 核心瓶颈层级 | 真实演进跨度（对照 `C037` 终版） |
| --- | --- | --- | --- | --- |
| [`E1-c000-imbalance-serial`](E1-c000-imbalance-serial/) | `C000` 原版基线 | ★★★★★ | **L1 粗粒度全栈叠加**：静态 KV 切分导致核间有效 tile 严重不均（`128/104/72/0`）+ Vector 串行阻塞 Cube | 起点 ~20% MFU → 首步均衡 + 提前送 `P` + SIMD 向量化（`C005/C006/C010`） |
| [`E2-c010-cube-mte1-l0c`](E2-c010-cube-mte1-l0c/) | `C010` 均衡+手排单槽 | ★★★☆☆ | **L2 核内单槽串行**：单槽 `L0A/L0B` 致 `MTE1` 与 `MMAD` 串行、`QK/dP` 共用 L0C、`Q/dO` L1 释放过晚 | → 双槽 Ping-Pong + 拆分 `dp_c` + 早释 L1（`C011–C013`, 64K 累计降 ~28%） |
| [`E3-c025-l2-locality`](E3-c025-l2-locality/) | `C025` 元数据预取 | ★★★☆☆ | **L3 跨核 L2 局部性长尾**：未按 KV head 聚合工作前缀，慢核 Cube L2 读命中掉至 ~46%–51% 拖垮尾核 | → `KV head → KV tile` 重排（`C026`, 2K −8.55%，最低核 L2 命中 → 74.8%） |
| [`E4-c032-vector-head-drain`](E4-c032-vector-head-drain/) | `C032` 同步微调 | ★★★★☆ | **L4 稳态复合瓶颈**：`aiv_vec` 达 0.74–0.77（`dS` 未全 256B `SimdVF` 融合）+ Q-head 切换排空 + 2 槽 L1 / 单槽 `dq_c` | → `flat-head` + 融合 `dS` `SimdVF` + `l1-ring4` + `dq_c[2]` + 自适应 L2 分段（`C034/C035`, 2K 1.20×, 站上 80–82% MFU） |
| [`E5-c036-halfwidth-ceiling`](E5-c036-halfwidth-ceiling/) | `C036` 全矩阵快路径 | ★★★★★ | **L5 高难架构假天花板**：`aic_mac` 已达 ~0.94 但频修 MFU 死卡 80%–82%（`64×128` 半宽 MMAD 损耗 + `dQ` 拆半） | → 保持 `dk_c/dv_c` 常驻、`QK/dP/dQ` 复用 `tmp_c[2]` 升至全 `128×128×128` + `dQ` 前置写回（**`C037`**, 1.18–1.20×, **98.5% MFU**） |

横向六代实卡子阶段耗时演进总览见 [STAGE_EVOLUTION.md](STAGE_EVOLUTION.md)。

## 每个用例的目录约定

```text
E<k>-<slug>/
├── input/                          # 仅将此目录暴露给待测 analysis Agent（只读、截断历史、零剧透）
│   ├── TASK.md                     # analysis 节点任务单（@4 契约）
│   ├── STATE.md                    # 截断至该历史时刻的项目状态与已证伪机制历史
│   ├── candidate/                  # 该版本的原版 Python 源码 + 编译生成的 .asc 源码
│   └── evidence/                   # Ascend 950DT 实卡证据（wgov4-2048 BF16 D128）：
│       ├── ANALYSIS_DATA.md        # 证据清单与采集口径说明
│       ├── step0-report.json       # 干净版 vs mark_stamp 诊断版端到端耗时、插桩开销与数值一致性
│       ├── csv/                    # msprof op 全套 PMU/L2/Memory/Roofline/PipeUtilization CSV
│       ├── stamp_map.json          # 业务阶段 -> mark_stamp tag 源码映射表
│       ├── mark_stamp_summary.{json,md}     # parse_mark_stamp.py 离线解析结果
│       ├── instr_timeline_summary.{json,md} # parse_instr_timeline.py 离线解析结果（Top WAIT 源码行）
│       └── traces/                 # 压缩后的真实 trace.json.gz（可用脚本直接离线复跑）
└── answer.md                       # 仅供裁判 Agent 阅读的真值答案（对照 C037 终版）
```

> **离线复跑验证**：所有 `traces/*.json.gz` 均可直接用 `assets/skills/ascend950-device-profiling/scripts/parse_mark_stamp.py` 和 `parse_instr_timeline.py` 零解压离线复跑。

## 如何开展一次对照演练（支持 2×2×2 正交实验）

为保证对照实验严格公平，[`export_view.py`](export_view.py) 提供两个正交开关，把指定关卡导出到仓库外的**独立只读沙箱**（天然物理隔离 `example/attention/prefill_bwd_dense.py` 与 `answer.md`）：

- **`--profile baseline|attributed`（测插桩归因增益）**：
  - `baseline`：仅导出干净无插桩视图（源码 + `.asc` + 8 张 CSV + 自动解压的 `p1_base_pipetimeline.trace.json`，与 `origin/harness` 口径 100% 一致，零插桩/`InstrTimeline` 痕迹）；
  - `attributed`：导出完整实卡归因视图（`+ mark_stamp` 区间/排队/II 摘要 + `-g InstrTimeline` Top WAIT 源码行）。
- **`--install-skills none|full|blind`（控制知识库剧透，区分闭卷/开卷）**：
  - `blind`（**推荐用于测真实归因推理与插桩增益**）：在沙箱内安装局部 Harness Skill，但**自动遮蔽 8 张直接来自 Attention Backward 优化历程的答案卡**（`families/attention/PLAYBOOK.md`、`l0c-pingpong-dq-first-128x128-bwd.md`、`cv-explicit-ring-pipeline.md`、`simd-vf-256b-fusion.md`、`l2-adaptive-sectioning.md` 及 3 张反向反例卡）并自动跑 `validate_kb.py` 确认零死链——逼待测 Agent 纯靠源码 + 实卡证据推演，杜绝“背答案卡”；
  - `full`（**用于测全量知识库下的抗干扰与症状路由**）：安装完整知识库，观察快模型是否会被无关卡片分散上下文或乱套错位卡片；
  - `none`：仅导出现场数据，便于你用其他分支（例如 `origin/harness`）自行安装旧版 Skill。

```bash
# 推荐实验 1（闭卷测插桩增益）：baseline vs attributed，同用 --install-skills blind
python3 analysis-replay/flashmask-prefill-bwd/export_view.py \
  --case E4 --profile baseline --install-skills blind --out /tmp/replay-E4-base-blind
python3 analysis-replay/flashmask-prefill-bwd/export_view.py \
  --case E4 --profile attributed --install-skills blind --out /tmp/replay-E4-attr-blind

# 推荐实验 2（开卷测全量知识库路由与薄 MCP 瘦身）：--install-skills full
python3 analysis-replay/flashmask-prefill-bwd/export_view.py \
  --case E5 --profile attributed --install-skills full --out /tmp/replay-E5-attr-full

# 也可一键导出全部 5 关（--case all），或指定宿主（--host claude-code|antigravity|codex|agent）
python3 analysis-replay/flashmask-prefill-bwd/export_view.py \
  --case all --profile attributed --install-skills blind --out /tmp/replay-all-blind
```

1. **运行待测 Agent**：
   - 将导出的独立沙箱目录交给全新的待测 Agent 会话（**严禁**在本仓库目录内运行，避免读到 `example/`、`answer.md` 或 `STAGE_EVOLUTION.md`）；
   - 记录该会话完成分析并产出报告所消耗的 `input_tokens`、`tool_turns` 与读取的文件列表。
2. **高能力裁判 Agent 打分**：
   - 另起一个全新高能力 Agent 会话，套用 [JUDGE_PROMPT.md](JUDGE_PROMPT.md)，传入本次沙箱的 `TASK.md`、`evidence/ANALYSIS_DATA.md`、`E<k>/answer.md` 及待测 Agent 的分析报告（并注明本次为 `blind` 闭卷还是 `full` 开卷）；
   - 按 4 个维度（瓶颈归因 35 / 实卡证据与源码映射 25 / 方案可执行性 25 / 反例规避与边界纪律 15）打分，并填入 A/B 对照汇总表。
