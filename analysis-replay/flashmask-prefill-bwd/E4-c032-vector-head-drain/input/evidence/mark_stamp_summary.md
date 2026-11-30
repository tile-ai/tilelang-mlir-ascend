# Ascend950 `PipeTimeline + mark_stamp` 离线归因摘要

- **Trace**: `evidence/traces/p4_stamped_pipetimeline.trace.json.gz` (`sha256: 6d42cb301cf5a7c8...`)
- **采样核数**: 12 (core0.cubecore, core0.veccore0, core0.veccore1, core1.cubecore, core1.veccore0, core1.veccore1, ... +6)
- **整核时间跨度（span）**: `274.777 us` | **X 事件数**: `93578`

## 完整性与插桩告警

- **WARNING**: Unbalanced start/stop/Region counts for tag 1 on CUBE: core0.cubecore(start=204,stop=231,region=188), core1.cubecore(start=195,stop=222,region=174), core3.cubecore(start=191,stop=225,region=171) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 1 on SCALAR: core0.cubecore(start=208,stop=193,region=193), core1.cubecore(start=202,stop=191,region=190), core3.cubecore(start=190,stop=174,region=173) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 2 on CUBE: core0.cubecore(start=229,stop=196,region=181), core1.cubecore(start=219,stop=199,region=175), core3.cubecore(start=225,stop=212,region=189) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 2 on SCALAR: core0.cubecore(start=141,stop=137,region=132), core1.cubecore(start=150,stop=147,region=141), core3.cubecore(start=142,stop=136,region=128) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 3 on CUBE: core0.cubecore(start=195,stop=237,region=187), core1.cubecore(start=191,stop=235,region=182), core3.cubecore(start=211,stop=228,region=190) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 3 on SCALAR: core0.cubecore(start=136,stop=151,region=122), core1.cubecore(start=142,stop=150,region=126), core3.cubecore(start=144,stop=156,region=128) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 4 on CUBE: core0.cubecore(start=235,stop=229,region=215), core1.cubecore(start=239,stop=232,region=218), core3.cubecore(start=229,stop=216,region=200) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 4 on SCALAR: core0.cubecore(start=182,stop=205,region=151), core1.cubecore(start=179,stop=197,region=144), core3.cubecore(start=192,stop=191,region=147) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 5 on CUBE: core0.cubecore(start=221,stop=146,region=131), core1.cubecore(start=222,stop=153,region=135), core3.cubecore(start=207,stop=148,region=134) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 5 on SCALAR: core0.cubecore(start=210,stop=219,region=204), core1.cubecore(start=186,stop=201,region=174), core3.cubecore(start=195,stop=216,region=185) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 6 on FIXP: core0.cubecore(start=214,stop=223,region=190), core1.cubecore(start=219,stop=208,region=179), core3.cubecore(start=203,stop=206,region=166) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 6 on SCALAR: core0.cubecore(start=191,stop=229,region=181), core1.cubecore(start=200,stop=223,region=186), core3.cubecore(start=211,stop=228,region=196) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 7 on CUBE: core0.cubecore(start=163,stop=231,region=151), core1.cubecore(start=159,stop=228,region=148), core3.cubecore(start=165,stop=214,region=146) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 7 on SCALAR: core0.cubecore(start=219,stop=214,region=188), core1.cubecore(start=202,stop=214,region=177), core3.cubecore(start=210,stop=222,region=186) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 8 on FIXP: core0.cubecore(start=226,stop=229,region=218), core1.cubecore(start=219,stop=235,region=213), core3.cubecore(start=224,stop=237,region=216) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 8 on SCALAR: core0.cubecore(start=169,stop=151,region=148), core1.cubecore(start=172,stop=161,region=159), core3.cubecore(start=160,stop=152,region=147) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 9 on FIXP: core0.cubecore(start=200,stop=237,region=189), core1.cubecore(start=200,stop=234,region=186), core3.cubecore(start=212,stop=232,region=194) (+1 more)
- **WARNING**: Unbalanced start/stop/Region counts for tag 9 on SCALAR: core0.cubecore(start=138,stop=131,region=125), core1.cubecore(start=143,stop=144,region=134), core3.cubecore(start=132,stop=139,region=128) (+1 more)

## 1. 标注区间汇总（`Region<tag>`，按执行 Pipe 归因）

| Tag | 阶段名称 | 执行 Pipe | 源码位置 | 次数 | 均值 (us) | P50 (us) | P95 (us) | 最大 (us) | 占核跨度 | 发射→执行排队 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `QK_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:233` | 727 | 0.2012 | 0.1976 | 0.1976 | 1.5018 | 16.02% | 0.3439 |
| 2 | `dP_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:256` | 726 | 0.1704 | 0.1558 | 0.1976 | 0.9212 | 13.55% | 0.4650 |
| 3 | `dV_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:285` | 738 | 0.1709 | 0.1558 | 0.1976 | 1.4909 | 13.81% | 0.6457 |
| 4 | `dK_GEMM` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:304` | 839 | 0.1685 | 0.1558 | 0.1976 | 0.9042 | 15.49% | 0.7091 |
| 5 | `dQ_GEMM_HI` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:316` | 549 | 0.1403 | 0.0782 | 0.7973 | 1.2261 | 8.44% | 0.6657 |
| 6 | `FIXP_dQ` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:327` | 720 | 0.1905 | 0.1842 | 0.2285 | 1.0315 | 15.02% | 0.5486 |
| 7 | `dQ_GEMM_LO` | `CUBE` | `flashmask_tilelang_npu/prefill_bwd.py:323` | 602 | 0.1568 | 0.1200 | 0.5645 | 1.6024 | 10.34% | 0.7192 |
| 8 | `FIXP_QK` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:246` | 866 | 0.1065 | 0.0976 | 0.1327 | 1.4279 | 10.10% | 0.4685 |
| 9 | `FIXP_dP` | `FIXP` | `flashmask_tilelang_npu/prefill_bwd.py:268` | 759 | 0.1691 | 0.1606 | 0.1655 | 0.9176 | 14.06% | 0.6085 |
| 10 | `VEC_P_SLOW_MASKED` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:359` | 128 | 0.2332 | 0.2297 | 0.2461 | 0.2461 | 1.38% | 3.2443 |
| 11 | `VEC_P_FAST` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:391` | 1936 | 0.1649 | 0.1600 | 0.1727 | 0.2121 | 14.78% | 2.5192 |
| 12 | `VEC_dS` | `VECTOR` | `flashmask_tilelang_npu/prefill_bwd.py:437` | 2064 | 0.5482 | 0.5467 | 0.5509 | 0.5636 | 52.37% | 2.3372 |

## 2. 单点打标步距（`MarkStamp<tag>`，稳态 II / 迭代间隔）

| Tag | 名称 | Pipe | 源码位置 | 核数 | 总次数 | 均值步距 (us) | P50 步距 (us) | 最小/最大步距 (us) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 30 | `Q_STEP_ITER_TICK` | `SCALAR` | `flashmask_tilelang_npu/prefill_bwd.py:209` | 4 | 944 | 0.9479 | 0.8673 | 0.2939 / 4.0891 |

## 3. 原生 Pipe 活跃跨度（区间并集）

| Pipe | 采样核数 | 核均活跃 (us) | 最小 (us) | 最大 (us) |
| --- | ---: | ---: | ---: | ---: |
| `CUBE` | 4 | 202.826 | 200.825 | 204.742 |
| `FIXP` | 4 | 125.238 | 123.527 | 127.172 |
| `MTE1` | 4 | 144.670 | 142.010 | 146.307 |
| `MTE2` | 12 | 41.742 | 25.502 | 77.002 |
| `MTE3` | 8 | 48.946 | 47.506 | 50.642 |
| `SCALAR` | 12 | 101.633 | 96.309 | 112.913 |
| `VECTOR` | 8 | 211.112 | 210.585 | 211.805 |

