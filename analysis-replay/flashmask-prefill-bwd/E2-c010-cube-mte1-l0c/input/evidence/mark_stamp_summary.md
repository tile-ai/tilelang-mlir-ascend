# Ascend950 `PipeTimeline + mark_stamp` 离线归因摘要

- **Trace**: `evidence/traces/p4_stamped_pipetimeline.trace.json.gz` (`sha256: 29116560b5c8ca5f...`)
- **采样核数**: 12 (core0.cubecore, core0.veccore0, core0.veccore1, core1.cubecore, core1.veccore0, core1.veccore1, ... +6)
- **整核时间跨度（span）**: `570.254 us` | **X 事件数**: `120504`

## 完整性与插桩告警

- **WARNING**: Unbalanced start/stop/Region counts for tag 1 on CUBE: core3.cubecore(start=257,stop=258,region=257)

## 1. 标注区间汇总（`Region<tag>`，按执行 Pipe 归因）

| Tag | 阶段名称 | 执行 Pipe | 源码位置 | 次数 | 均值 (us) | P50 (us) | P95 (us) | 最大 (us) | 占核跨度 | 发射→执行排队 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `QK_GEMM` | `CUBE` | `flashmask_tilelang_npu/balanced.py:403` | 1031 | 0.1976 | 0.1976 | 0.1976 | 0.1976 | 9.48% | 1.2083 |
| 2 | `dP_GEMM` | `CUBE` | `flashmask_tilelang_npu/balanced.py:415` | 1032 | 0.2034 | 0.2036 | 0.2036 | 0.2036 | 9.77% | 1.0903 |
| 3 | `dV_GEMM` | `CUBE` | `flashmask_tilelang_npu/balanced.py:432` | 1032 | 0.2039 | 0.1982 | 0.2109 | 0.2109 | 9.79% | 1.3730 |
| 4 | `dK_GEMM` | `CUBE` | `flashmask_tilelang_npu/balanced.py:439` | 1032 | 0.1976 | 0.1976 | 0.1976 | 0.2091 | 9.49% | 1.5045 |
| 5 | `dQ_GEMM_HI` | `CUBE` | `flashmask_tilelang_npu/balanced.py:446` | 1032 | 0.1200 | 0.1200 | 0.1200 | 0.1200 | 5.76% | 1.3075 |
| 6 | `FIXP_dQ` | `FIXP` | `flashmask_tilelang_npu/balanced.py:458` | 1032 | 0.1844 | 0.1836 | 0.1851 | 0.1970 | 8.86% | 0.9673 |
| 7 | `dQ_GEMM_LO` | `CUBE` | `flashmask_tilelang_npu/balanced.py:454` | 1032 | 0.1200 | 0.1200 | 0.1200 | 0.1200 | 5.76% | 1.1729 |
| 8 | `FIXP_QK` | `FIXP` | `flashmask_tilelang_npu/balanced.py:407` | 1032 | 0.1017 | 0.0976 | 0.0976 | 0.1885 | 4.88% | 1.2628 |
| 9 | `FIXP_dP` | `FIXP` | `flashmask_tilelang_npu/balanced.py:418` | 1032 | 0.0978 | 0.0976 | 0.0976 | 0.1109 | 4.70% | 1.3094 |
| 10 | `VEC_P_SLOW_MASKED` | `VECTOR` | `flashmask_tilelang_npu/balanced.py:472` | 36 | 0.2332 | 0.2279 | 0.2442 | 0.2442 | 0.80% | 5.8674 |
| 11 | `VEC_P_FAST` | `VECTOR` | `flashmask_tilelang_npu/balanced.py:504` | 2028 | 0.1641 | 0.1588 | 0.1715 | 0.1994 | 7.76% | 5.6143 |
| 12 | `VEC_dS` | `VECTOR` | `flashmask_tilelang_npu/balanced.py:530` | 2064 | 0.5637 | 0.5491 | 0.6042 | 0.6042 | 27.14% | 5.2601 |

## 2. 单点打标步距（`MarkStamp<tag>`，稳态 II / 迭代间隔）

| Tag | 名称 | Pipe | 源码位置 | 核数 | 总次数 | 均值步距 (us) | P50 步距 (us) | 最小/最大步距 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 30 | `Q_STEP_ITER_TICK` | `SCALAR` | `flashmask_tilelang_npu/balanced.py:391` | 4 | 1079 | 1.9765 | 2.0024 | 0.1266 / 3.6588 |

## 3. 原生 Pipe 活跃跨度（区间并集）

| Pipe | 采样核数 | 核均活跃 (us) | 最小 (us) | 最大 (us) |
| --- | ---: | ---: | ---: | ---: |
| `CUBE` | 4 | 323.047 | 323.047 | 323.047 |
| `FIXP` | 4 | 144.337 | 143.513 | 144.830 |
| `MTE1` | 4 | 164.312 | 164.051 | 164.890 |
| `MTE2` | 12 | 54.531 | 24.907 | 127.436 |
| `MTE3` | 8 | 32.324 | 29.692 | 35.738 |
| `SCALAR` | 12 | 58.259 | 53.673 | 67.170 |
| `VECTOR` | 8 | 209.868 | 208.599 | 211.278 |

