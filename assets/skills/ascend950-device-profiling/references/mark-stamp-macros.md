# TileLang `mark_stamp` 宏、窗口控制与 `stamp_map.json` 契约

本参考文档提供在 TileLang（Ascend950 后端）中零编译器改造接入硬件 `DFX_REGION` 打标的最小模板。

## 1. 纯 Python TileLang 打标宏

在 kernel 模块顶部定义受诊断开关控制的宏；默认关闭时完全不生成任何额外 IR 或硬件指令：

```python
import os
import tilelang.language as T

ENABLE_MARK_STAMP = os.environ.get("ENABLE_MARK_STAMP", "0") == "1"

# 仅允许在零屏障 pipe 上用于热循环：PIPE_M / PIPE_V / PIPE_FIX / PIPE_S
# 警告：PIPE_MTE1 / PIPE_MTE2 / PIPE_MTE3 会被 bisheng 自动插入 pipe_barrier！
SAFE_HOT_LOOP_PIPES = frozenset({"PIPE_M", "PIPE_V", "PIPE_FIX", "PIPE_S"})


@T.macro
def stamp_start(pipe: str, tag: int):
    if ENABLE_MARK_STAMP:
        assert 1 <= tag <= 1023, f"Region tag must be in 1..1023, got {tag}"
        T.call_extern("void", f"bisheng::cce::mark_stamp<{pipe}>", T.uint16(tag | 0x400))


@T.macro
def stamp_stop(pipe: str, tag: int):
    if ENABLE_MARK_STAMP:
        assert 1 <= tag <= 1023, f"Region tag must be in 1..1023, got {tag}"
        T.call_extern("void", f"bisheng::cce::mark_stamp<{pipe}>", T.uint16(tag | 0xC00))


@T.macro
def stamp_point(pipe: str, tag: int):
    """发射单周期点事件 MarkStamp<tag>，适合测量循环步距（稳态 II）。"""
    if ENABLE_MARK_STAMP:
        assert 1 <= tag <= 1023, f"Point tag must be in 1..1023, got {tag}"
        T.call_extern("void", f"bisheng::cce::mark_stamp<{pipe}>", T.uint16(tag))
```

### 在 AIC / AIV 子核中的典型用法

```python
# AIC 侧：测量单次 GEMM 与 FIXPIPE 写回区间
stamp_start("PIPE_M", 1)
T.gemm(a_l0, b_l0, c_l0, init=True)
stamp_stop("PIPE_M", 1)

stamp_start("PIPE_FIX", 6)
T.copy(c_l0, out_gm[...])
stamp_stop("PIPE_FIX", 6)

# AIV 侧：区分快/慢向量分支（自动统计真实分支命中率与各自耗时）
if is_boundary_block:
    stamp_start("PIPE_V", 11)
    # masked softmax / slow path
    stamp_stop("PIPE_V", 11)
else:
    stamp_start("PIPE_V", 12)
    # unmasked fast path
    stamp_stop("PIPE_V", 12)

# 主循环迭代起点单点打标：用相邻 MarkStamp30 间隔直接读出真实稳态 II
stamp_point("PIPE_S", 30)
```

## 2. 长序列稳态窗口门控（可选）

当使用 `InstrTimeline` 遇到 1024 指令每 pipe 上限时，可在诊断构建中利用 CANN 9.3 提供的窗口门控只采集稳态若干迭代（仍需受诊断开关保护，默认关闭）：

```python
@T.macro
def prof_window_start():
    T.call_extern("void", "bisheng::cce::metrics_prof_start")


@T.macro
def prof_window_stop():
    T.call_extern("void", "bisheng::cce::metrics_prof_stop")
```

> 使用前先在目标环境的 CANN 头文件中核对 `metrics_prof_start` / `metrics_prof_stop`（或 `AscendC::MetricsProfStart/Stop`）签名是否可用。

## 3. 上卡前 `.asc` 发射审计（防错位/漏打）

在提交真机采集前，务必在本地或构建阶段导出并保存 `.asc` 源码，校验每个 tag 的起止次数完全配对且命中预期位置：

```python
import collections
import re
from pathlib import Path

asc_src = kernel.get_kernel_source()
Path(diag_dir / "op-device_kernel.asc").write_text(asc_src, encoding="utf-8")

hits = re.findall(r"mark_stamp<([A-Z0-9_]+)>\s*\(\s*(?:static_cast<[^>]+>\()?\s*(\d+)", asc_src)
starts = collections.Counter()
stops = collections.Counter()
points = collections.Counter()
for pipe, raw_id in hits:
    val = int(raw_id)
    if val >= 0xC00:
        stops[(pipe, val & 0x3FF)] += 1
    elif val >= 0x400:
        starts[(pipe, val & 0x3FF)] += 1
    else:
        points[(pipe, val)] += 1

assert starts == stops, f"Unbalanced mark_stamp start/stop in ASC: starts={starts}, stops={stops}"
```

## 4. `stamp_map.json` 伴随契约（`operator-harness/stamp-map@1`）

随诊断构建生成并保存至同一诊断目录，供 `scripts/parse_mark_stamp.py --stamp-map` 自动绑定人类可读阶段名与源码行：

```json
{
  "schema": "operator-harness/stamp-map@1",
  "kernel": "actual_device_kernel_name",
  "notes": "Diagnostic-only mark_stamp build; excluded from acceptance timing",
  "tags": {
    "1": {
      "name": "QK_GEMM",
      "pipe": "PIPE_M",
      "kind": "region",
      "source": "kernel.py:210",
      "notes": "128x128 Q @ K^T"
    },
    "6": {
      "name": "FIXP_dQ",
      "pipe": "PIPE_FIX",
      "kind": "region",
      "source": "kernel.py:248",
      "notes": "FP32 atomic-add dQ writeback"
    },
    "11": {
      "name": "VEC_P_SLOW_MASKED",
      "pipe": "PIPE_V",
      "kind": "region",
      "source": "kernel.py:312"
    },
    "12": {
      "name": "VEC_P_FAST",
      "pipe": "PIPE_V",
      "kind": "region",
      "source": "kernel.py:338"
    },
    "30": {
      "name": "Q_TILE_ITER_TICK",
      "pipe": "PIPE_S",
      "kind": "point",
      "source": "kernel.py:195"
    }
  }
}
```

- `pipe` 字段同时接受编译器枚举名（`PIPE_M` / `PIPE_V` / `PIPE_FIX` / `PIPE_S`）与 trace 轨道名（`CUBE` / `VECTOR` / `FIXP` / `SCALAR`）。
- `kind` 可选 `"region"`（默认）或 `"point"`。
