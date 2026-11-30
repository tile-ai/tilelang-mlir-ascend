# Ascend950 `PipeTimeline + mark_stamp` 离线归因摘要

- **Trace**: `evidence/traces/p4_stamped_pipetimeline.trace.json.gz` (`sha256: 15d5f58de6aac2b6...`)
- **采样核数**: 12 (core0.cubecore, core0.veccore0, core0.veccore1, core1.cubecore, core1.veccore0, core1.veccore1, ... +6)
- **整核时间跨度（span）**: `306.633 us` | **X 事件数**: `95455`

## 完整性与插桩告警

- **WARNING**: Unbalanced start/stop/Region counts for tag 1 on CUBE: core0.cubecore(start=200,stop=233,region=183), core1.cubecore(start=244,stop=248,region=235), core3.cubecore(start=211,stop=230,region=190) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 1 on SCALAR: core0.cubecore(start=176,stop=162,region=160), core1.cubecore(start=204,stop=200,region=194), core3.cubecore(start=180,stop=162,region=162) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 2 on CUBE: core0.cubecore(start=236,stop=207,region=190), core1.cubecore(start=247,stop=221,region=216), core3.cubecore(start=230,stop=204,region=185) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 2 on SCALAR: core0.cubecore(start=129,stop=123,region=117), core1.cubecore(start=182,stop=168,region=165), core3.cubecore(start=137,stop=132,region=123) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 3 on CUBE: core0.cubecore(start=208,stop=226,region=182), core1.cubecore(start=219,stop=227,region=200), core3.cubecore(start=199,stop=226,region=177) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 3 on SCALAR: core0.cubecore(start=170,stop=201,region=149), core1.cubecore(start=165,stop=215,region=142), core3.cubecore(start=170,stop=207,region=149) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 4 on CUBE: core0.cubecore(start=215,stop=166,region=152), core1.cubecore(start=219,stop=171,region=160), core3.cubecore(start=215,stop=170,region=154) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 4 on SCALAR: core0.cubecore(start=185,stop=203,region=159), core1.cubecore(start=221,stop=245,region=213), core3.cubecore(start=180,stop=212,region=157) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 5 on CUBE: core0.cubecore(start=175,stop=220,region=167), core1.cubecore(start=180,stop=210,region=169), core3.cubecore(start=182,stop=214,region=169) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 5 on SCALAR: core0.cubecore(start=196,stop=224,region=187), core1.cubecore(start=243,stop=250,region=241), core3.cubecore(start=210,stop=222,region=199) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 6 on FIXP: core0.cubecore(start=212,stop=228,region=191), core1.cubecore(start=238,stop=249,region=233), core3.cubecore(start=222,stop=224,region=194) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 6 on SCALAR: core0.cubecore(start=198,stop=229,region=190), core1.cubecore(start=228,stop=229,region=208), core3.cubecore(start=194,stop=224,region=184) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 7 on CUBE: core0.cubecore(start=186,stop=218,region=165), core1.cubecore(start=216,stop=242,region=204), core3.cubecore(start=188,stop=220,region=162) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 7 on SCALAR: core0.cubecore(start=217,stop=220,region=187), core1.cubecore(start=245,stop=243,region=234), core3.cubecore(start=212,stop=223,region=196) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 8 on FIXP: core0.cubecore(start=231,stop=233,region=216), core1.cubecore(start=248,stop=245,region=239), core3.cubecore(start=229,stop=245,region=222) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 8 on SCALAR: core0.cubecore(start=147,stop=137,region=132), core1.cubecore(start=193,stop=193,region=186), core3.cubecore(start=148,stop=140,region=132) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 9 on FIXP: core0.cubecore(start=211,stop=197,region=165), core1.cubecore(start=223,stop=215,region=196), core3.cubecore(start=199,stop=201,region=160) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 9 on SCALAR: core0.cubecore(start=111,stop=118,region=97), core1.cubecore(start=160,stop=153,region=140), core3.cubecore(start=131,stop=131,region=112) (+1 more)

## 1. 标注区间汇总（`Region<tag>`，按执行 Pipe 归因）

| Tag | 阶段名称 | 执行 Pipe | 源码位置 | 次数 | 均值 (us) | P50 (us) | P95 (us) | 最大 (us) | 占核跨度 | 发射→执行排队 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `QK_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:222` | 816 | 0.1944 | 0.1976 | 0.2030 | 1.0158 | 16.24% | 0.4923 |
| 2 | `dP_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:244` | 779 | 0.1735 | 0.1558 | 0.1976 | 0.9636 | 13.84% | 0.5861 |
| 3 | `dV_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:270` | 735 | 0.1800 | 0.1558 | 0.1976 | 1.1467 | 13.54% | 0.7846 |
| 4 | `dK_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:281` | 617 | 0.1935 | 0.1436 | 0.8515 | 1.7885 | 12.22% | 0.7667 |
| 5 | `dQ_GEMM_HI` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:288` | 679 | 0.0878 | 0.0782 | 0.0782 | 3.1758 | 6.10% | 0.6252 |
| 6 | `FIXP_dQ` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:299` | 817 | 0.1908 | 0.1842 | 0.2279 | 1.4448 | 15.96% | 0.5280 |
| 7 | `dQ_GEMM_LO` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:295` | 719 | 0.1411 | 0.1200 | 0.1200 | 0.8988 | 10.39% | 0.6550 |
| 8 | `FIXP_QK` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:235` | 891 | 0.1064 | 0.0976 | 0.1261 | 0.7836 | 9.70% | 0.6197 |
| 9 | `FIXP_dP` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:256` | 693 | 0.2016 | 0.1618 | 0.7211 | 1.1527 | 14.30% | 0.7610 |
| 10 | `VEC_P_SLOW_MASKED` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:331` | 36 | 0.2329 | 0.2297 | 0.2424 | 0.2424 | 1.56% | 3.3878 |
| 11 | `VEC_P_FAST` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:363` | 2028 | 0.1638 | 0.1600 | 0.1727 | 0.1727 | 14.78% | 2.7165 |
| 12 | `VEC_dS` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:409` | 2064 | 0.5495 | 0.5467 | 0.5618 | 0.5909 | 50.48% | 2.4504 |

## 2. 单点打标步距（`MarkStamp<tag>`，稳态 II / 迭代间隔）

| Tag | 名称 | Pipe | 源码位置 | 核数 | 总次数 | 均值步距 (us) | P50 步距 (us) | 最小/最大步距 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 30 | `Q_STEP_ITER_TICK` | `SCALAR` | `flashmask_tilelang_npu/prefill_bwd.py:209` | 4 | 955 | 1.0008 | 0.8721 | 0.1939 / 4.2618 |

## 3. 原生 Pipe 活跃跨度（区间并集）

| Pipe | 采样核数 | 核均活跃 (us) | 最小 (us) | 最大 (us) |
| --- | ---: | ---: | ---: | ---: |
| `CUBE` | 4 | 204.083 | 198.204 | 215.227 |
| `FIXP` | 4 | 130.282 | 121.841 | 148.376 |
| `MTE1` | 4 | 149.373 | 147.140 | 151.471 |
| `MTE2` | 12 | 42.929 | 25.416 | 106.877 |
| `MTE3` | 8 | 50.283 | 46.967 | 55.087 |
| `SCALAR` | 12 | 82.599 | 73.530 | 86.915 |
| `VECTOR` | 8 | 210.051 | 208.373 | 211.017 |

