# Ascend950 `PipeTimeline + mark_stamp` 离线归因摘要

- **Trace**: `evidence/traces/p4_stamped_pipetimeline.trace.json.gz` (`sha256: 148cb4a531606962...`)
- **采样核数**: 12 (core0.cubecore, core0.veccore0, core0.veccore1, core1.cubecore, core1.veccore0, core1.veccore1, ... +6)
- **整核时间跨度（span）**: `263.215 us` | **X 事件数**: `85723`

## 完整性与插桩告警

- **WARNING**: Unbalanced start/stop/Region counts for tag 1 on CUBE: core0.cubecore(start=193,stop=211,region=160), core1.cubecore(start=195,stop=204,region=161), core3.cubecore(start=198,stop=204,region=164) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 1 on SCALAR: core0.cubecore(start=197,stop=147,region=144), core1.cubecore(start=184,stop=155,region=154), core3.cubecore(start=205,stop=156,region=154) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 2 on CUBE: core0.cubecore(start=207,stop=179,region=152), core1.cubecore(start=200,stop=184,region=150), core3.cubecore(start=205,stop=177,region=143) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 2 on SCALAR: core0.cubecore(start=122,stop=120,region=111), core1.cubecore(start=147,stop=132,region=128), core3.cubecore(start=136,stop=128,region=124) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 3 on CUBE: core0.cubecore(start=181,stop=226,region=163), core1.cubecore(start=187,stop=227,region=167), core3.cubecore(start=179,stop=222,region=167) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 3 on SCALAR: core0.cubecore(start=168,stop=196,region=152), core1.cubecore(start=152,stop=175,region=142), core3.cubecore(start=158,stop=187,region=141) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 4 on CUBE: core0.cubecore(start=226,stop=172,region=158), core1.cubecore(start=229,stop=191,region=180), core3.cubecore(start=225,stop=196,region=179) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 4 on SCALAR: core0.cubecore(start=194,stop=196,region=149), core1.cubecore(start=207,stop=202,region=168), core3.cubecore(start=203,stop=203,region=171) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 5 on CUBE: core0.cubecore(start=157,stop=177,region=123), core1.cubecore(start=174,stop=156,region=117), core3.cubecore(start=176,stop=165,region=128) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 5 on SCALAR: core0.cubecore(start=197,stop=208,region=181), core1.cubecore(start=195,stop=211,region=184), core3.cubecore(start=197,stop=209,region=191) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 6 on FIXP: core0.cubecore(start=195,stop=208,region=159), core1.cubecore(start=216,stop=212,region=181), core3.cubecore(start=198,stop=198,region=159) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 6 on SCALAR: core0.cubecore(start=181,stop=212,region=160), core1.cubecore(start=181,stop=213,region=165), core3.cubecore(start=182,stop=211,region=160) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 7 on CUBE: core0.cubecore(start=195,stop=204,region=163), core1.cubecore(start=182,stop=230,region=172), core3.cubecore(start=186,stop=211,region=162) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 7 on SCALAR: core0.cubecore(start=202,stop=216,region=180), core1.cubecore(start=197,stop=217,region=176), core3.cubecore(start=200,stop=218,region=179) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 8 on FIXP: core0.cubecore(start=216,stop=212,region=197), core1.cubecore(start=205,stop=213,region=189), core3.cubecore(start=205,stop=206,region=181) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 8 on SCALAR: core0.cubecore(start=143,stop=129,region=123), core1.cubecore(start=156,stop=153,region=143), core3.cubecore(start=149,stop=139,region=134) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 9 on FIXP: core0.cubecore(start=181,stop=216,region=157), core1.cubecore(start=180,stop=228,region=163), core3.cubecore(start=182,stop=225,region=169) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 9 on SCALAR: core0.cubecore(start=123,stop=143,region=118), core1.cubecore(start=139,stop=144,region=131), core3.cubecore(start=127,stop=131,region=119) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 11 on VECTOR: core1.veccore1(start=244,stop=243,region=243)

## 1. 标注区间汇总（`Region<tag>`，按执行 Pipe 归因）

| Tag | 阶段名称 | 执行 Pipe | 源码位置 | 次数 | 均值 (us) | P50 (us) | P95 (us) | 最大 (us) | 占核跨度 | 发射→执行排队 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `QK_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:271` | 646 | 0.2135 | 0.1976 | 0.2067 | 0.9618 | 16.44% | 0.3934 |
| 2 | `dP_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:284` | 598 | 0.1854 | 0.1558 | 0.2421 | 1.3752 | 13.22% | 0.5179 |
| 3 | `dV_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:301` | 656 | 0.1774 | 0.1558 | 0.1976 | 1.9945 | 13.88% | 0.6310 |
| 4 | `dK_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:314` | 689 | 0.1719 | 0.1558 | 0.1558 | 1.2242 | 14.12% | 0.6643 |
| 5 | `dQ_GEMM_HI` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:326` | 495 | 0.1792 | 0.0782 | 0.8448 | 1.6200 | 10.57% | 0.6377 |
| 6 | `FIXP_dQ` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:337` | 673 | 0.1951 | 0.1842 | 0.2412 | 1.3133 | 15.65% | 0.6074 |
| 7 | `dQ_GEMM_LO` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:333` | 667 | 0.1394 | 0.1200 | 0.1200 | 1.2879 | 11.09% | 0.6382 |
| 8 | `FIXP_QK` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:275` | 765 | 0.0987 | 0.0976 | 0.0976 | 0.6733 | 9.00% | 0.4791 |
| 9 | `FIXP_dP` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:287` | 650 | 0.1856 | 0.1612 | 0.1733 | 0.9212 | 14.38% | 0.6599 |
| 10 | `VEC_P_SLOW_MASKED` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:372` | 128 | 0.2362 | 0.2333 | 0.2461 | 0.2473 | 1.45% | 2.4108 |
| 11 | `VEC_P_FAST` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:404` | 1935 | 0.1648 | 0.1697 | 0.1727 | 0.1976 | 15.26% | 2.6709 |
| 12 | `VEC_dS` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:430` | 2062 | 0.1504 | 0.1515 | 0.1642 | 0.1715 | 14.83% | 2.6224 |

## 2. 单点打标步距（`MarkStamp<tag>`，稳态 II / 迭代间隔）

| Tag | 名称 | Pipe | 源码位置 | 核数 | 总次数 | 均值步距 (us) | P50 步距 (us) | 最小/最大步距 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 30 | `Q_STEP_ITER_TICK` | `SCALAR` | `flashmask_tilelang_npu/prefill_bwd.py:249` | 4 | 864 | 0.9509 | 0.8576 | 0.2273 / 4.3606 |

## 3. 原生 Pipe 活跃跨度（区间并集）

| Pipe | 采样核数 | 核均活跃 (us) | 最小 (us) | 最大 (us) |
| --- | ---: | ---: | ---: | ---: |
| `CUBE` | 4 | 191.689 | 189.664 | 193.377 |
| `FIXP` | 4 | 114.816 | 113.661 | 115.769 |
| `MTE1` | 4 | 143.795 | 142.545 | 144.442 |
| `MTE2` | 12 | 44.518 | 25.978 | 103.568 |
| `MTE3` | 8 | 44.255 | 40.322 | 49.181 |
| `SCALAR` | 12 | 90.093 | 81.823 | 105.555 |
| `VECTOR` | 8 | 107.373 | 107.039 | 107.662 |

